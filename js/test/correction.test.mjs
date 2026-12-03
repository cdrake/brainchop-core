// Unit test for the pen-correction session on a synthetic final layer (no GPU).
// Run after `npm run build:webgpu`: node --test test/correction.test.mjs
import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const dist = fileURLToPath(new URL('../dist/index.js', import.meta.url))
const DIM = 256, NVOX = DIM ** 3

// Two features: f0 = i / 255 (the fastest storage axis), f1 = 1. Brain where 10*f0 - 5 > 0, i.e. i >= 128.
function syntheticState() {
  const cs = 4, csHalf = 4, x4Valid = 64, rowStrideY = csHalf * x4Valid
  const y8 = new Uint32Array(DIM * DIM * rowStrideY)
  for (let z = 0; z < DIM; z++) for (let y = 0; y < DIM; y++) {
    const row = z * DIM + y
    const q0 = z, q1 = 255
    for (let x4 = 0; x4 < x4Valid; x4++) {
      y8[row * rowStrideY + 0 * x4Valid + x4] = (q0 | (q0 << 8) | (q0 << 16) | (q0 << 24)) >>> 0
      y8[row * rowStrideY + 1 * x4Valid + x4] = (q1 | (q1 << 8) | (q1 << 16) | (q1 << 24)) >>> 0
    }
  }
  const momMain = new Float32Array(DIM * DIM * 2 * cs * 4)
  for (let r = 0; r < momMain.length; r += 4) { momMain[r + 2] = 0; momMain[r + 3] = 1 }   // block min 0, span 1
  const momStats = new Float32Array((cs * 2 + 4) * 4)
  for (let c = 0; c < cs; c++) { momStats[(c * 2 + 1) * 4] = 1; momStats[(c * 2 + 1) * 4 + 1] = 0 }   // scale 1, shift 0
  return {
    layout: 'std', chan: 2, cs, csHalf, splitHalves: false, rowStrideY, x4Valid, activation: 'relu', nclass: 2,
    y8: [y8, null], momMain, momStats,
    classifier: { w: Float32Array.from([0, 0, 10, -5]), b: Float32Array.from([0, 0]) },   // [k * chan + c]
    clsStrips: null,
  }
}
const idx = (i, j, k) => i + DIM * j + DIM * DIM * k

test('pen correction: decode, refit near the stroke, leave far voxels alone', { skip: !existsSync(dist) && 'build first' }, async () => {
  const { CorrectionSession } = await import(dist)
  const raw = new Uint8Array(NVOX)
  for (let v = 0; v < NVOX; v++) raw[v] = (v & 255) >= 128 ? 1 : 0
  const header = { dims: [3, 256, 256, 256, 1, 1, 1, 1], pixDims: [1, 1, 1, 1, 1, 1, 1, 1], stoXyz: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }
  const s = new CorrectionSession({
    state: syntheticState(), rawLabels: raw, mask: raw.slice(), conformedImg: new Uint8Array(NVOX),
    conformedAffine: header.stoXyz, origHeader: header, origDims: [256, 256, 256],
  })

  const f = s.features(idx(200, 3, 9))
  assert.ok(Math.abs(f[0] - 200 / 255) < 1e-6 && Math.abs(f[1] - 1) < 1e-6, 'feature decode')
  assert.deepEqual(s.selfCheck(97).disagree, 0, 'CPU labels reproduce the engine labels')

  // The user says i = 128..135 is not brain, on axial-like plane k = 128, rows j = 100..156.
  const vox = []
  for (let j = 100; j <= 156; j++) for (let i = 128; i <= 135; i++) vox.push(idx(i, j, 128))
  const r = s.update([{ voxels: vox, label: 0 }], { scope: 'local' })
  assert.ok(r.confirmedVoxels > 0, 'unpainted voxels on the stroke slice are confirmed')
  for (const v of vox) assert.equal(r.mask[v], 0, 'painted voxels keep the painted label')
  assert.equal(r.mask[idx(130, 128, 131)], 0, 'the fix spreads to a neighbouring slice')
  assert.equal(r.mask[idx(130, 128, 10)], 1, 'far away the mask is unchanged')
  assert.equal(r.mask[idx(200, 128, 131)], 1, 'clear brain near the stroke stays brain')
  assert.ok(r.changedVoxels > vox.length, 'the update changes more than the painted voxels')

  assert.equal(s.reset()[idx(130, 128, 128)], 1, 'reset restores the original mask')
})

test('pen correction, MLP head: painted labels kept, remove-only strokes never add brain', { skip: !existsSync(dist) && 'build first' }, async () => {
  const { CorrectionSession } = await import(dist)
  const raw = new Uint8Array(NVOX)
  for (let v = 0; v < NVOX; v++) raw[v] = (v & 255) >= 128 ? 1 : 0
  const header = { dims: [3, 256, 256, 256, 1, 1, 1, 1], pixDims: [1, 1, 1, 1, 1, 1, 1, 1], stoXyz: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }
  const s = new CorrectionSession({
    state: syntheticState(), rawLabels: raw, mask: raw.slice(), conformedImg: new Uint8Array(NVOX),
    conformedAffine: header.stoXyz, origHeader: header, origDims: [256, 256, 256],
  })
  const vox = []
  for (let j = 100; j <= 156; j++) for (let i = 128; i <= 135; i++) vox.push(idx(i, j, 128))
  const r = s.update([{ voxels: vox, label: 0 }], { head: 'mlp', scope: 'everywhere', steps: 60, anchors: 20000 })
  for (const v of vox) assert.equal(r.mask[v], 0, 'painted voxels keep the painted label')
  let added = 0
  for (let v = 0; v < NVOX; v++) if (r.mask[v] && !raw[v]) added++
  assert.equal(added, 0, 'only Not-brain strokes: the MLP head removes but never adds')
  assert.equal(r.mask[idx(250, 128, 128)], 1, 'clear brain stays brain')
})
