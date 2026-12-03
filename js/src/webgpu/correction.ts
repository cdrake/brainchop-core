/*
 * Pen correction for MindGrab: refit the final 1x1 classifier from user strokes.
 *
 * After a WebGPU V4 run with `correction: true`, the engine hands back the last
 * hidden layer's resident state (8-bit pre-norm output, per-block ranges and the
 * GroupNorm scale/shift). From it this module recomputes the classifier's exact
 * input features at any voxel on the CPU, so a correction never re-runs the
 * network:
 *
 *   1. The user paints voxels with a label (brain / not brain) on one slice.
 *   2. Unpainted voxels near each stroke on that same slice count as "correct as
 *      shown": the user looked at them and left them alone.
 *   3. The classifier (one weight per feature plus a bias, i.e. the brain-minus-
 *      background logit) is refit by logistic regression on painted + confirmed
 *      voxels, with a KL term holding a random sample of far-away voxels to the
 *      original prediction and a small L2 pull to the original weights.
 *   4. The refit classifier is applied near the strokes (full weight within
 *      `nearMm`, fading to zero at `farMm`) or everywhere, then the largest
 *      26-connected component is kept and painted voxels keep their label.
 *
 * All voxel indices are flat indices into the conformed 256^3 volume in storage
 * order: v = i + 256*j + 65536*k (the order of `conformedImage()`).
 */
import { largestBinaryComponent26 } from './bwlabels.js'
import { resliceVolumeData } from './reslice-volume.js'
import { writeNifti1, readNifti1, decodeNiftiVoxelsToFloat32, NIFTI_DT, NIFTI_INTENT_LABEL, type NiftiHeader } from './nifti.js'
import { isGzip, gunzip } from '../gzip.js'

const DIM = 256
const NVOX = DIM * DIM * DIM

/** What `execute(..., { captureFinalLayer: true })` returns as `finalLayer`. */
export interface FinalLayerState {
  layout: 'std'
  chan: number
  cs: number
  csHalf: number
  splitHalves: boolean
  rowStrideY: number
  x4Valid: number
  activation: string
  nclass: number
  y8: [Uint32Array, Uint32Array | null]
  momMain: Float32Array
  momStats: Float32Array
  classifier: { w: Float32Array; b: Float32Array }
  clsStrips: Uint32Array | null
}

/** One pen stroke: conformed voxel indices that all received `label`. */
export interface CorrectionStroke {
  voxels: ArrayLike<number>
  /** 1 = brain, 0 = not brain. */
  label: 0 | 1
}

export interface CorrectionUpdateOptions {
  /** 'local' (default) applies the refit classifier only near the strokes. */
  scope?: 'local' | 'everywhere'
  /** Full weight within this distance of a painted voxel, in mm (default 10). */
  nearMm?: number
  /** Zero weight beyond this distance, in mm; also the confirmed radius (default 25). */
  farMm?: number
  /** Far-away voxels held to the original prediction (default 30000). */
  anchors?: number
  /** Adam steps (default 250). */
  steps?: number
  /** Adam learning rate (default 3e-3). */
  learningRate?: number
  /** Seed for anchor sampling, so repeated updates are reproducible (default 1). */
  seed?: number
  /**
   * Treat unpainted voxels near each stroke, on the slice it was drawn on, as
   * correct as shown (default true). Turn off when strokes cover only part of
   * an error on their slice, or the unpainted rest of that error counts against them.
   */
  confirmUnpainted?: boolean
  /**
   * Weight of the far-away voxels held to the original prediction, relative to
   * the strokes (default 1). Lower it to let strokes change more of the mask,
   * for example 0.1 to fix a mistake that runs all around the brain.
   */
  anchorWeight?: number
  /**
   * Which head to refit. 'linear' (default) refits MindGrab's own 1x1 classifier.
   * 'mlp' (experimental) adds a small residual MLP over the classifier's features plus the
   * image intensity, which can fix errors the linear head cannot (for example a hand label that
   * leaves out the outer CSF). It anchors to the original near the brain surface as well as far
   * away, and by default only moves voxels in the direction a stroke asked for.
   */
  head?: 'linear' | 'mlp'
  /** MLP head only: change voxels only in a direction some stroke asked for (default true). */
  directional?: boolean
}

export interface CorrectionUpdateResult {
  /** Corrected binary mask, conformed storage order. */
  mask: Uint8Array
  /** Voxels that differ from the original MindGrab mask. */
  changedVoxels: number
  paintedVoxels: number
  confirmedVoxels: number
  /** Time spent refitting and re-applying, ms. */
  elapsedMs: number
}

export interface CorrectionSessionInit {
  state: FinalLayerState
  /** Raw network labels before connected-component cleanup (conformed order). */
  rawLabels: Uint8Array
  /** MindGrab's mask after cleanup (conformed order). */
  mask: Uint8Array
  /** The conformed uint8 volume the network saw. */
  conformedImg: Uint8Array
  /** Conformed voxel-to-world affine, row-major 4x4 (16 numbers). */
  conformedAffine: ArrayLike<number>
  /** Input image header and grid, for native-space output. */
  origHeader: NiftiHeader
  origDims: [number, number, number]
}

const K_GELU = 0.7978845608028654
function geluTanh(x: number): number {
  let u = K_GELU * (x + 0.044715 * x * x * x)
  if (u > 9) u = 9
  else if (u < -9) u = -9
  return 0.5 * x * (1 + Math.tanh(u))
}
function geluTanhGrad(x: number): number {
  const x2 = x * x
  let u = K_GELU * (x + 0.044715 * x2 * x)
  if (u > 9) u = 9
  else if (u < -9) u = -9
  const t = Math.tanh(u)
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * K_GELU * (1 + 3 * 0.044715 * x2)
}
const ACT: Record<string, (x: number) => number> = {
  gelu_tanh: geluTanh,
  relu: (x) => (x > 0 ? x : 0),
  elu: (x) => (x >= 0 ? x : Math.exp(Math.max(x, -20)) - 1),
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** 2-D chamfer distance (1, sqrt 2) from seed pixels on a w*h grid. */
function chamfer2d(seed: Uint8Array, w: number, h: number): Float32Array {
  const D = new Float32Array(w * h).fill(1e9)
  const r2 = Math.SQRT2
  for (let i = 0; i < D.length; i++) if (seed[i]) D[i] = 0
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x
    let d = D[i]
    if (x > 0) d = Math.min(d, D[i - 1] + 1)
    if (y > 0) {
      d = Math.min(d, D[i - w] + 1)
      if (x > 0) d = Math.min(d, D[i - w - 1] + r2)
      if (x < w - 1) d = Math.min(d, D[i - w + 1] + r2)
    }
    D[i] = d
  }
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) {
    const i = y * w + x
    let d = D[i]
    if (x < w - 1) d = Math.min(d, D[i + 1] + 1)
    if (y < h - 1) {
      d = Math.min(d, D[i + w] + 1)
      if (x < w - 1) d = Math.min(d, D[i + w + 1] + r2)
      if (x > 0) d = Math.min(d, D[i + w - 1] + r2)
    }
    D[i] = d
  }
  return D
}

export class CorrectionSession {
  /** Model the session belongs to. */
  readonly model = 'mindgrab'
  /** MindGrab's mask after cleanup, conformed storage order. */
  readonly originalMask: Uint8Array
  /** The mask after the most recent update (or the original). */
  currentMask: Uint8Array

  private readonly st: FinalLayerState
  private readonly raw: Uint8Array
  private readonly conformedImg: Uint8Array
  private readonly affine: number[]
  private readonly origHeader: NiftiHeader
  private readonly origDims: [number, number, number]
  private readonly act: (x: number) => number
  private readonly rowOk: Uint8Array
  private readonly w0: Float64Array   // brain-minus-background classifier weights
  private readonly c0: number
  private readonly feat = new Float64Array(64)
  private confirmed = new Map<number, number>()
  private lastStrokeKeys = new Set<string>()
  private extras: { I: Float32Array; Is: Float32Array; mean: number[]; sd: number[] } | null = null
  private surface: Int32Array | null = null
  private deep: Int32Array | null = null

  constructor(init: CorrectionSessionInit) {
    const st = init.state
    if (st.nclass !== 2) throw new Error('pen correction supports two-class (mask) models only')
    const act = ACT[st.activation]
    if (!act) throw new Error(`pen correction: unsupported activation '${st.activation}'`)
    this.st = st
    this.act = act
    this.raw = init.rawLabels
    this.originalMask = init.mask
    this.currentMask = init.mask
    this.conformedImg = init.conformedImg
    this.affine = Array.from(init.conformedAffine)
    this.origHeader = init.origHeader
    this.origDims = init.origDims
    // Engine rows (z = i, y = j) that the classifier actually ran on.
    this.rowOk = new Uint8Array(DIM * DIM)
    if (!st.clsStrips) this.rowOk.fill(1)
    else for (const pk of st.clsStrips) {
      const z = pk >>> 8, y4 = pk & 255
      for (let t = 0; t < 4; t++) this.rowOk[z * DIM + y4 * 4 + t] = 1
    }
    const { w, b } = st.classifier
    this.w0 = new Float64Array(st.chan)
    for (let c = 0; c < st.chan; c++) this.w0[c] = w[st.chan + c] - w[c]
    this.c0 = b[1] - b[0]
  }

  /** Whether the network's classifier ran at this voxel (outside the head it may be skipped). */
  isComputed(v: number): boolean {
    return this.rowOk[(v & 255) * DIM + ((v >> 8) & 255)] === 1
  }

  /** The classifier's input features at voxel v, written into `out` (length >= chan). */
  features(v: number, out: Float64Array | Float32Array = this.feat): Float64Array | Float32Array {
    const st = this.st
    const z = v & 255, y = (v >> 8) & 255, x = v >>> 16
    const row = z * DIM + y
    const x4 = x >> 2, shift = (x & 3) * 8
    const hr = row * 2 + (x4 >> 5)
    const mm = st.momMain, ms = st.momStats, act = this.act
    for (let c = 0; c < st.chan; c++) {
      const hi = st.splitHalves && c >= st.csHalf
      const cl = hi ? c - st.csHalf : c
      const word = (hi ? st.y8[1]! : st.y8[0])[row * st.rowStrideY + cl * st.x4Valid + x4]
      const q = (word >>> shift) & 255
      const r = (hr * st.cs + c) * 4
      const yv = (q / 255) * mm[r + 3] + mm[r + 2]
      const s = (c * 2 + 1) * 4
      out[c] = act(yv * ms[s] + ms[s + 1])
    }
    return out
  }

  /** Brain-minus-background logit at voxel v for classifier (w, c); defaults to the original. */
  margin(v: number, w: ArrayLike<number> = this.w0, c: number = this.c0): number {
    const f = this.features(v)
    let m = c
    for (let k = 0; k < this.st.chan; k++) m += w[k] * f[k]
    return m
  }

  /**
   * Check that features decoded on the CPU reproduce the engine's own labels.
   * Returns how many computed voxels disagree (ties in fp16 make a handful normal).
   */
  selfCheck(sampleEvery = 1): { checked: number; disagree: number } {
    let checked = 0, disagree = 0
    for (let v = 0; v < NVOX; v += sampleEvery) {
      if (!this.isComputed(v)) continue
      checked++
      if ((this.margin(v) > 0 ? 1 : 0) !== (this.raw[v] > 0 ? 1 : 0)) disagree++
    }
    return { checked, disagree }
  }

  /** Forget all strokes and return to MindGrab's mask. */
  reset(): Uint8Array {
    this.confirmed = new Map()
    this.lastStrokeKeys = new Set()
    this.currentMask = this.originalMask
    return this.currentMask
  }

  /**
   * Refit the classifier from all strokes so far and return the corrected mask.
   * Pass every stroke each time (the session works out which ones are new).
   */
  update(strokes: CorrectionStroke[], options: CorrectionUpdateOptions = {}): CorrectionUpdateResult {
    if (options.head === 'mlp') return this.updateMlp(strokes, options)
    const t0 = performance.now()
    const near = options.nearMm ?? 10, far = options.farMm ?? 25
    const nAnchor = options.anchors ?? 30000, steps = options.steps ?? 250, lr = options.learningRate ?? 3e-3
    const local = (options.scope ?? 'local') === 'local'
    const chan = this.st.chan

    // Painted voxels (later strokes win).
    const painted = new Map<number, number>()
    for (const s of strokes) for (let i = 0; i < s.voxels.length; i++) painted.set(s.voxels[i] | 0, s.label)
    if (painted.size === 0) throw new Error('pen correction: no painted voxels')

    // Confirmed voxels from strokes not seen before: same slice, within farMm, not painted.
    for (const s of strokes) {
      const key = `${s.label}:${s.voxels.length}:${s.voxels[0]}:${s.voxels[s.voxels.length - 1]}`
      if (this.lastStrokeKeys.has(key)) continue
      this.lastStrokeKeys.add(key)
      this.addConfirmed(s.voxels, painted, far)
    }
    for (const v of painted.keys()) this.confirmed.delete(v)

    const sIdx: number[] = [], sLab: number[] = []
    for (const [v, l] of painted) if (this.isComputed(v)) { sIdx.push(v); sLab.push(l) }
    if (sIdx.length === 0) throw new Error('pen correction: the strokes are outside the region the network evaluated')
    const cIdx: number[] = [], cLab: number[] = []
    if (options.confirmUnpainted ?? true) for (const [v, l] of this.confirmed) if (this.isComputed(v)) { cIdx.push(v); cLab.push(l) }

    // Distance from painted voxels (bounded box) -> gate and anchor exclusion.
    const { dist, box } = this.distanceFrom(sIdx, far)
    const distAt = (v: number): number => {
      const i = v & 255, j = (v >> 8) & 255, k = v >>> 16
      if (i < box[0] || i > box[3] || j < box[1] || j > box[4] || k < box[2] || k > box[5]) return 1e9
      return dist[((k - box[2]) * (box[4] - box[1] + 1) + (j - box[1])) * (box[3] - box[0] + 1) + (i - box[0])]
    }
    const rnd = mulberry32(options.seed ?? 1)
    const aIdx: number[] = []
    for (let tries = 0; aIdx.length < nAnchor && tries < nAnchor * 50; tries++) {
      const v = Math.floor(rnd() * NVOX)
      if (!this.isComputed(v) || (cIdx.length && this.confirmed.has(v)) || painted.has(v) || distAt(v) <= near) continue
      aIdx.push(v)
    }

    // Feature matrix: painted | confirmed | anchors.
    const all = sIdx.concat(cIdx, aIdx)
    const n = all.length, F = new Float32Array(n * chan)
    for (let r = 0; r < n; r++) this.features(all[r], F.subarray(r * chan, (r + 1) * chan))
    const ns = sIdx.length, nc = cIdx.length, na = aIdx.length
    const pa = new Float64Array(na)   // original P(brain) at anchors
    for (let r = 0; r < na; r++) {
      let m = this.c0
      const o = (ns + nc + r) * chan
      for (let k = 0; k < chan; k++) m += this.w0[k] * F[o + k]
      pa[r] = 1 / (1 + Math.exp(-m))
    }
    const y = new Float64Array(ns + nc)
    for (let r = 0; r < ns; r++) y[r] = sLab[r]
    for (let r = 0; r < nc; r++) y[ns + r] = cLab[r]

    // Logistic refit (two-class softmax == sigmoid of the logit difference), Adam.
    const P = chan + 1
    const theta = new Float64Array(P), th0 = new Float64Array(P)
    for (let k = 0; k < chan; k++) theta[k] = th0[k] = this.w0[k]
    theta[chan] = th0[chan] = this.c0
    const m1 = new Float64Array(P), m2 = new Float64Array(P), g = new Float64Array(P)
    const b1 = 0.9, b2 = 0.999, eps = 1e-8, lambda = 1e-3
    for (let it = 1; it <= steps; it++) {
      g.fill(0)
      const accum = (r0: number, r1: number, scale: number, target: (r: number) => number) => {
        for (let r = r0; r < r1; r++) {
          const o = r * chan
          let m = theta[chan]
          for (let k = 0; k < chan; k++) m += theta[k] * F[o + k]
          const d = (1 / (1 + Math.exp(-m)) - target(r)) * scale
          for (let k = 0; k < chan; k++) g[k] += d * F[o + k]
          g[chan] += d
        }
      }
      if (ns) accum(0, ns, 1 / ns, (r) => y[r])
      if (nc) accum(ns, ns + nc, 1 / nc, (r) => y[r])
      if (na) accum(ns + nc, n, (options.anchorWeight ?? 1) / na, (r) => pa[r - ns - nc])   // d KL(pa || p) / d logit
      for (let k = 0; k < P; k++) {
        g[k] += 2 * lambda * (theta[k] - th0[k])
        m1[k] = b1 * m1[k] + (1 - b1) * g[k]
        m2[k] = b2 * m2[k] + (1 - b2) * g[k] * g[k]
        theta[k] -= lr * (m1[k] / (1 - b1 ** it)) / (Math.sqrt(m2[k] / (1 - b2 ** it)) + eps)
      }
    }
    const w1 = theta.subarray(0, chan), c1 = theta[chan]

    // Apply: start from the raw network labels, replace the gated region, clean up.
    const lab = this.raw.slice()
    const apply = (v: number, gate: number) => {
      if (!this.isComputed(v) || gate <= 0) return
      const f = this.features(v)
      let mNew = c1, mOld = this.c0
      for (let k = 0; k < chan; k++) { mNew += w1[k] * f[k]; mOld += this.w0[k] * f[k] }
      lab[v] = gate * mNew + (1 - gate) * mOld > 0 ? 1 : 0
    }
    if (local) {
      const bw = box[3] - box[0] + 1, bh = box[4] - box[1] + 1
      for (let k = box[2]; k <= box[5]; k++) for (let j = box[1]; j <= box[4]; j++) for (let i = box[0]; i <= box[3]; i++) {
        const d = dist[((k - box[2]) * bh + (j - box[1])) * bw + (i - box[0])]
        if (d < far) apply(i + DIM * j + DIM * DIM * k, Math.min(1, (far - d) / (far - near)))
      }
    } else {
      for (let v = 0; v < NVOX; v++) apply(v, 1)
    }
    const mask = largestBinaryComponent26(lab, [DIM, DIM, DIM], true) as Uint8Array
    for (const [v, l] of painted) mask[v] = l
    let changed = 0
    for (let v = 0; v < NVOX; v++) if (mask[v] !== this.originalMask[v]) changed++
    this.currentMask = mask
    return { mask, changedVoxels: changed, paintedVoxels: ns, confirmedVoxels: nc, elapsedMs: performance.now() - t0 }
  }

  /** The conformed uint8 volume the network saw, as a NIfTI file (display this). */
  conformedImage(): Uint8Array {
    return writeNifti1(this.origHeader, this.conformedImg, {
      dims: [DIM, DIM, DIM], pixDims: [1, 1, 1], affine: this.affine,
      datatypeCode: NIFTI_DT.UINT8, sclSlope: 1, sclInter: 0, calMin: 0, calMax: 0,
      descrip: 'brainchop conformed input',
    })
  }

  /** A mask (default: current) as a conformed-grid NIfTI. */
  conformedMask(mask: Uint8Array = this.currentMask): Uint8Array {
    return writeNifti1(this.origHeader, mask, {
      dims: [DIM, DIM, DIM], pixDims: [1, 1, 1], affine: this.affine,
      datatypeCode: NIFTI_DT.UINT8, sclSlope: 1, sclInter: 0, calMin: 0, calMax: 0,
      intentCode: NIFTI_INTENT_LABEL, descrip: 'brainchop mindgrab corrected mask',
    })
  }

  /** A mask (default: current) resliced to the input image's grid, as a NIfTI. */
  nativeMask(mask: Uint8Array = this.currentMask): Uint8Array {
    const rows = (m: number[]) => [m.slice(0, 4), m.slice(4, 8), m.slice(8, 12), m.slice(12, 16)]
    const resliced = resliceVolumeData({
      srcImg: mask, srcDims: [DIM, DIM, DIM], srcAffine: rows(this.affine),
      dstDims: this.origDims, dstAffine: rows(Array.from(this.origHeader.stoXyz)),
      isLabel: false, isProbability: false, dstTypedArrayKind: 'Uint8Array',
    })
    const img = resliced.img as Uint8Array
    const bin = new Uint8Array(img.length)
    for (let i = 0; i < img.length; i++) bin[i] = img[i] > 0 ? 1 : 0
    return writeNifti1(this.origHeader, bin, {
      datatypeCode: NIFTI_DT.UINT8, sclSlope: 1, sclInter: 0, calMin: 0, calMax: 0,
      intentCode: NIFTI_INTENT_LABEL, descrip: 'brainchop mindgrab corrected mask',
    })
  }

  /**
   * Bring a reference mask (for example a hand-labeled brain mask, any grid,
   * .nii or .nii.gz) onto the conformed grid: voxels > 0 count as brain,
   * nearest-neighbour resampling. Compare it with `currentMask` or `dice()`.
   */
  async conformReference(file: ArrayBuffer | Uint8Array): Promise<Uint8Array> {
    let bytes = file instanceof Uint8Array ? file : new Uint8Array(file)
    if (isGzip(bytes)) bytes = await gunzip(bytes)
    const ref = readNifti1(bytes)
    const vals = decodeNiftiVoxelsToFloat32(ref.data, ref.header.sclSlope, ref.header.sclInter)
    const bin = new Uint8Array(vals.length)
    for (let i = 0; i < vals.length; i++) bin[i] = vals[i] > 0 ? 1 : 0
    const rows = (m: number[]) => [m.slice(0, 4), m.slice(4, 8), m.slice(8, 12), m.slice(12, 16)]
    const dims = [ref.header.dims[1], ref.header.dims[2], ref.header.dims[3]]
    const out = resliceVolumeData({
      srcImg: bin, srcDims: dims, srcAffine: rows(Array.from(ref.header.affine)),
      dstDims: [DIM, DIM, DIM], dstAffine: rows(this.affine),
      isLabel: true, labelOutputType: 'uint8',
    }).img as Uint8Array
    const mask = new Uint8Array(NVOX)
    for (let v = 0; v < NVOX; v++) mask[v] = out[v] > 0 ? 1 : 0
    return mask
  }

  /** Dice overlap and disagreement count between two conformed masks. */
  static dice(a: Uint8Array, b: Uint8Array): { dice: number; differ: number; extra: number; missing: number } {
    let both = 0, sa = 0, sb = 0, extra = 0, missing = 0
    for (let v = 0; v < a.length; v++) {
      const x = a[v] > 0, y = b[v] > 0
      if (x) sa++
      if (y) sb++
      if (x && y) both++
      else if (x) extra++
      else if (y) missing++
    }
    return { dice: sa + sb ? (2 * both) / (sa + sb) : 1, differ: extra + missing, extra, missing }
  }

  // --- internals -------------------------------------------------------------

  // ---- Experimental MLP head ---------------------------------------------------------------
  // margin(x) = w.x + c + v.gelu(A x + a), x = [15 features, intensity, smoothed intensity, intensity^2]
  // (extras standardized over the volume). Starts equal to MindGrab's classifier (extra weights and v are 0).
  // In simulation (12 scans) the linear head's ceiling on these features is about +0.3 Dice points over
  // MindGrab, and three strokes gave it +0.5 (painted voxels count). With anchors far away, near the surface
  // and deep inside the brain at weight 10, the MLP gave +0.2 to +2.4 points on the four hardest scans.

  private static readonly NX = 3
  private static readonly HID = 16

  private ensureExtras(): void {
    if (this.extras) return
    const img = this.conformedImg, I = new Float32Array(NVOX)
    for (let v = 0; v < NVOX; v++) I[v] = img[v] / 255
    // Separable Gaussian, sigma 1 voxel, radius 4 (as scipy.ndimage.gaussian_filter).
    const kr = 4, ker = new Float32Array(2 * kr + 1)
    let ks = 0
    for (let t = -kr; t <= kr; t++) ks += (ker[t + kr] = Math.exp(-0.5 * t * t))
    for (let t = 0; t < ker.length; t++) ker[t] /= ks
    let a = I.slice(), b = new Float32Array(NVOX)
    for (const stride of [1, DIM, DIM * DIM]) {
      for (let v = 0; v < NVOX; v++) {
        const p = Math.floor(v / stride) % DIM
        let acc = 0
        for (let t = -kr; t <= kr; t++) {
          let q = p + t
          if (q < 0) q = -q - 1                       // reflect, like scipy's default mode
          else if (q >= DIM) q = 2 * DIM - q - 1
          acc += ker[t + kr] * a[v + (q - p) * stride]
        }
        b[v] = acc
      }
      const tmp = a; a = b; b = tmp
    }
    const Is = a
    const mean = [0, 0, 0], sq = [0, 0, 0]
    for (let v = 0; v < NVOX; v++) {
      const x0 = I[v], x1 = Is[v], x2 = x0 * x0
      mean[0] += x0; mean[1] += x1; mean[2] += x2; sq[0] += x0 * x0; sq[1] += x1 * x1; sq[2] += x2 * x2
    }
    const sd = [0, 0, 0]
    for (let k = 0; k < 3; k++) { mean[k] /= NVOX; sd[k] = Math.sqrt(Math.max(sq[k] / NVOX - mean[k] * mean[k], 0)) + 1e-6 }
    this.extras = { I, Is, mean, sd }
  }

  private inputs(v: number, out: Float64Array): Float64Array {
    const chan = this.st.chan
    this.features(v, out)
    const e = this.extras!, x0 = e.I[v]
    out[chan] = (x0 - e.mean[0]) / e.sd[0]
    out[chan + 1] = (e.Is[v] - e.mean[1]) / e.sd[1]
    out[chan + 2] = (x0 * x0 - e.mean[2]) / e.sd[2]
    return out
  }

  /** Voxels of the original mask that touch background (6-neighborhood). */
  private ensureSurface(): Int32Array {
    if (this.surface) return this.surface
    const m = this.originalMask, out: number[] = []
    for (let k = 1; k < DIM - 1; k++) for (let j = 1; j < DIM - 1; j++) for (let i = 1; i < DIM - 1; i++) {
      const v = i + DIM * j + DIM * DIM * k
      if (m[v] && (!m[v - 1] || !m[v + 1] || !m[v - DIM] || !m[v + DIM] || !m[v - DIM * DIM] || !m[v + DIM * DIM])) out.push(v)
    }
    return (this.surface = Int32Array.from(out))
  }

  /** Voxels of the original mask more than 5 voxels (6-neighbor erosion) from its surface. */
  private ensureDeep(): Int32Array {
    if (this.deep) return this.deep
    let a = this.originalMask.slice(), b = new Uint8Array(NVOX)
    for (let pass = 0; pass < 5; pass++) {
      b.fill(0)
      for (let k = 1; k < DIM - 1; k++) for (let j = 1; j < DIM - 1; j++) for (let i = 1; i < DIM - 1; i++) {
        const v = i + DIM * j + DIM * DIM * k
        b[v] = a[v] & a[v - 1] & a[v + 1] & a[v - DIM] & a[v + DIM] & a[v - DIM * DIM] & a[v + DIM * DIM]
      }
      const t = a; a = b; b = t
    }
    const out: number[] = []
    for (let v = 0; v < NVOX; v++) if (a[v]) out.push(v)
    return (this.deep = Int32Array.from(out))
  }

  private updateMlp(strokes: CorrectionStroke[], options: CorrectionUpdateOptions): CorrectionUpdateResult {
    const t0 = performance.now()
    const near = options.nearMm ?? 10, far = options.farMm ?? 25
    const steps = options.steps ?? 250, lr = options.learningRate ?? 3e-3
    const chan = this.st.chan, D = chan + CorrectionSession.NX, H = CorrectionSession.HID
    this.ensureExtras()
    const surf = this.ensureSurface()

    const painted = new Map<number, number>()
    for (const s of strokes) for (let i = 0; i < s.voxels.length; i++) painted.set(s.voxels[i] | 0, s.label)
    if (painted.size === 0) throw new Error('pen correction: no painted voxels')
    for (const s of strokes) {
      const key = `${s.label}:${s.voxels.length}:${s.voxels[0]}:${s.voxels[s.voxels.length - 1]}`
      if (this.lastStrokeKeys.has(key)) continue
      this.lastStrokeKeys.add(key)
      this.addConfirmed(s.voxels, painted, far)
    }
    for (const v of painted.keys()) this.confirmed.delete(v)
    const sIdx: number[] = [], sLab: number[] = []
    let anyBrain = false, anyNot = false
    for (const [v, l] of painted) {
      if (l) anyBrain = true; else anyNot = true
      if (this.isComputed(v)) { sIdx.push(v); sLab.push(l) }
    }
    if (sIdx.length === 0) throw new Error('pen correction: the strokes are outside the region the network evaluated')
    const cIdx: number[] = [], cLab: number[] = []
    if (options.confirmUnpainted ?? true) for (const [v, l] of this.confirmed) if (this.isComputed(v)) { cIdx.push(v); cLab.push(l) }

    const { dist, box } = this.distanceFrom(sIdx, far)
    const distAt = (v: number): number => {
      const i = v & 255, j = (v >> 8) & 255, k = v >>> 16
      if (i < box[0] || i > box[3] || j < box[1] || j > box[4] || k < box[2] || k > box[5]) return 1e9
      return dist[((k - box[2]) * (box[4] - box[1] + 1) + (j - box[1])) * (box[3] - box[0] + 1) + (i - box[0])]
    }
    // Anchors held to the original, all away from the strokes: a third anywhere, a third within 5 voxels of the
    // original brain surface, a third deep inside the original brain (a "not brain" stroke on the brainstem
    // otherwise teaches the head to cut out deep white matter, which looks similar).
    const rnd = mulberry32(options.seed ?? 1)
    const third = Math.floor((options.anchors ?? 100000) / 3)
    const ok = (v: number) => v >= 0 && v < NVOX && this.isComputed(v) && !painted.has(v) && !this.confirmed.has(v) && distAt(v) > near
    const aIdx: number[] = []
    const drawFrom = (pick: () => number) => {
      for (let tries = 0, got = 0; got < third && tries < third * 50; tries++) { const v = pick(); if (v >= 0 && ok(v)) { aIdx.push(v); got++ } }
    }
    drawFrom(() => Math.floor(rnd() * NVOX))
    if (surf.length) drawFrom(() => {
      const b = surf[Math.floor(rnd() * surf.length)]
      const di = Math.round(rnd() * 10 - 5), dj = Math.round(rnd() * 10 - 5), dk = Math.round(rnd() * 10 - 5)
      if (di * di + dj * dj + dk * dk > 25) return -1
      const i = (b & 255) + di, j = ((b >> 8) & 255) + dj, k = (b >>> 16) + dk
      return i < 0 || j < 0 || k < 0 || i >= DIM || j >= DIM || k >= DIM ? -1 : i + DIM * j + DIM * DIM * k
    })
    const deep = this.ensureDeep()
    if (deep.length) drawFrom(() => deep[Math.floor(rnd() * deep.length)])
    const aw = options.anchorWeight ?? 10

    // Inputs and targets.
    const ns = sIdx.length, nc = cIdx.length, na = aIdx.length, n = ns + nc + na
    const X = new Float32Array(n * D), tgt = new Float32Array(n), xv = new Float64Array(64)
    const all = sIdx.concat(cIdx, aIdx)
    for (let r = 0; r < n; r++) {
      this.inputs(all[r], xv)
      for (let k = 0; k < D; k++) X[r * D + k] = xv[k]
      if (r < ns) tgt[r] = sLab[r]
      else if (r < ns + nc) tgt[r] = cLab[r - ns]
      else {
        let m = this.c0
        for (let k = 0; k < chan; k++) m += this.w0[k] * xv[k]
        tgt[r] = 1 / (1 + Math.exp(-m))                    // original P(brain): cross-entropy to it has the KL gradient
      }
    }

    // Parameters: w (D), c, A (H x D), a (H), v (H).
    const iC = D, iA = D + 1, ia = iA + H * D, iv = ia + H, P = iv + H
    const th = new Float64Array(P), th0 = new Float64Array(P)
    for (let k = 0; k < chan; k++) th[k] = this.w0[k]
    th[iC] = this.c0
    const g0 = mulberry32((options.seed ?? 1) + 7)
    const gauss = () => { const u = Math.max(g0(), 1e-12), w = g0(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * w) }
    for (let q = 0; q < H * D; q++) th[iA + q] = gauss() / Math.sqrt(D)
    th0.set(th)
    const m1 = new Float64Array(P), m2 = new Float64Array(P), g = new Float64Array(P)
    const pre = new Float64Array(H), hid = new Float64Array(H)
    // Minibatches keep each step cheap in the browser: up to 4096 painted, 4096 confirmed, 8192 anchors.
    const bs = [Math.min(ns, 4096), Math.min(nc, 4096), Math.min(na, 8192)]
    const groups: Array<[number, number, number, number]> = [[0, ns, bs[0], 1], [ns, nc, bs[1], 1], [ns + nc, na, bs[2], aw]]
    const rb = mulberry32((options.seed ?? 1) + 13)
    const b1 = 0.9, b2 = 0.999, eps = 1e-8, lambda = 1e-3
    for (let it = 1; it <= steps; it++) {
      g.fill(0)
      for (const [off, cnt, take, wgt] of groups) {
        if (!cnt || !take) continue
        const scale = wgt / take
        for (let t = 0; t < take; t++) {
          const r = off + (take === cnt ? t : Math.floor(rb() * cnt)), o = r * D
          let m = th[iC]
          for (let k = 0; k < D; k++) m += th[k] * X[o + k]
          for (let h = 0; h < H; h++) {
            let z = th[ia + h]
            const ao = iA + h * D
            for (let k = 0; k < D; k++) z += th[ao + k] * X[o + k]
            pre[h] = z; hid[h] = geluTanh(z); m += th[iv + h] * hid[h]
          }
          const d = (1 / (1 + Math.exp(-m)) - tgt[r]) * scale
          for (let k = 0; k < D; k++) g[k] += d * X[o + k]
          g[iC] += d
          for (let h = 0; h < H; h++) {
            g[iv + h] += d * hid[h]
            const dz = d * th[iv + h] * geluTanhGrad(pre[h])
            if (dz === 0) continue
            g[ia + h] += dz
            const ao = iA + h * D
            for (let k = 0; k < D; k++) g[ao + k] += dz * X[o + k]
          }
        }
      }
      for (let q = 0; q < P; q++) {
        // L2 toward the start on the linear part and on v; A is free (v = 0 makes it inert at the start).
        if (q < iA || q >= iv) g[q] += 2 * lambda * (th[q] - th0[q])
        m1[q] = b1 * m1[q] + (1 - b1) * g[q]
        m2[q] = b2 * m2[q] + (1 - b2) * g[q] * g[q]
        th[q] -= lr * (m1[q] / (1 - b1 ** it)) / (Math.sqrt(m2[q] / (1 - b2 ** it)) + eps)
      }
    }

    // Apply everywhere the classifier ran.
    const dirOn = options.directional ?? true
    const removeOnly = dirOn && !anyBrain, addOnly = dirOn && !anyNot
    const lab = this.raw.slice()
    for (let v = 0; v < NVOX; v++) {
      if (!this.isComputed(v)) continue
      if ((removeOnly && !lab[v]) || (addOnly && lab[v])) continue   // could not change in this direction
      this.inputs(v, xv)
      let m = th[iC]
      for (let k = 0; k < D; k++) m += th[k] * xv[k]
      for (let h = 0; h < H; h++) {
        let z = th[ia + h]
        const ao = iA + h * D
        for (let k = 0; k < D; k++) z += th[ao + k] * xv[k]
        m += th[iv + h] * geluTanh(z)
      }
      lab[v] = m > 0 ? 1 : 0
    }
    const mask = largestBinaryComponent26(lab, [DIM, DIM, DIM], true) as Uint8Array
    if (dirOn) {
      const o = this.originalMask
      if (!anyBrain) for (let v = 0; v < NVOX; v++) mask[v] &= o[v]          // only "not brain" strokes: remove only
      if (!anyNot) for (let v = 0; v < NVOX; v++) mask[v] |= o[v]            // only "brain" strokes: add only
    }
    for (const [v, l] of painted) mask[v] = l
    let changed = 0
    for (let v = 0; v < NVOX; v++) if (mask[v] !== this.originalMask[v]) changed++
    this.currentMask = mask
    return { mask, changedVoxels: changed, paintedVoxels: ns, confirmedVoxels: nc, elapsedMs: performance.now() - t0 }
  }

  private addConfirmed(voxels: ArrayLike<number>, painted: Map<number, number>, radius: number): void {
    const n = voxels.length
    if (!n) return
    const ci = new Int32Array(n), cj = new Int32Array(n), ck = new Int32Array(n)
    for (let t = 0; t < n; t++) { const v = voxels[t] | 0; ci[t] = v & 255; cj[t] = (v >> 8) & 255; ck[t] = v >>> 16 }
    // The stroke's slice: the axis along which it varies least.
    const uniq = [new Set(ci).size, new Set(cj).size, new Set(ck).size]
    const axis = uniq.indexOf(Math.min(...uniq))
    const coords = [ci, cj, ck]
    const [u, w] = [0, 1, 2].filter((a) => a !== axis)
    const byPlane = new Map<number, number[]>()
    for (let t = 0; t < n; t++) {
      const p = coords[axis][t]
      let list = byPlane.get(p)
      if (!list) byPlane.set(p, list = [])
      list.push(t)
    }
    for (const [p, list] of byPlane) {
      const seed = new Uint8Array(DIM * DIM)
      for (const t of list) seed[coords[w][t] * DIM + coords[u][t]] = 1
      const D = chamfer2d(seed, DIM, DIM)
      const c = [0, 0, 0]
      c[axis] = p
      for (let b = 0; b < DIM; b++) for (let a = 0; a < DIM; a++) {
        const q = b * DIM + a
        if (seed[q] || D[q] > radius) continue
        c[u] = a; c[w] = b
        const v = c[0] + DIM * c[1] + DIM * DIM * c[2]
        if (!painted.has(v)) this.confirmed.set(v, this.currentMask[v])
      }
    }
  }

  /** 3-D chamfer distance (1, sqrt2, sqrt3) from voxels, inside their bounding box grown by `pad`. */
  private distanceFrom(voxels: number[], pad: number): { dist: Float32Array; box: number[] } {
    const lo = [DIM, DIM, DIM], hi = [-1, -1, -1]
    for (const v of voxels) {
      const c = [v & 255, (v >> 8) & 255, v >>> 16]
      for (let a = 0; a < 3; a++) { if (c[a] < lo[a]) lo[a] = c[a]; if (c[a] > hi[a]) hi[a] = c[a] }
    }
    const P = Math.ceil(pad) + 1
    for (let a = 0; a < 3; a++) { lo[a] = Math.max(0, lo[a] - P); hi[a] = Math.min(DIM - 1, hi[a] + P) }
    const bw = hi[0] - lo[0] + 1, bh = hi[1] - lo[1] + 1, bd = hi[2] - lo[2] + 1
    const D = new Float32Array(bw * bh * bd).fill(1e9)
    for (const v of voxels) D[(((v >>> 16) - lo[2]) * bh + (((v >> 8) & 255) - lo[1])) * bw + ((v & 255) - lo[0])] = 0
    const nb: number[][] = []
    for (let dk = -1; dk <= 1; dk++) for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
      if ((dk * bh + dj) * bw + di < 0) nb.push([dk, dj, di, Math.hypot(dk, dj, di)])
    }
    for (const dir of [1, -1]) {
      for (let k = dir > 0 ? 0 : bd - 1; dir > 0 ? k < bd : k >= 0; k += dir)
        for (let j = dir > 0 ? 0 : bh - 1; dir > 0 ? j < bh : j >= 0; j += dir)
          for (let i = dir > 0 ? 0 : bw - 1; dir > 0 ? i < bw : i >= 0; i += dir) {
            const idx = (k * bh + j) * bw + i
            let d = D[idx]
            for (const [dk, dj, di, wgt] of nb) {
              const kk = k + dir * dk, jj = j + dir * dj, ii = i + dir * di
              if (kk < 0 || jj < 0 || ii < 0 || kk >= bd || jj >= bh || ii >= bw) continue
              const cand = D[(kk * bh + jj) * bw + ii] + wgt
              if (cand < d) d = cand
            }
            D[idx] = d
          }
    }
    return { dist: D, box: [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]] }
  }
}
