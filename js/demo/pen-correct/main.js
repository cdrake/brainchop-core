// MindGrab pen-correction demo for @brainchop/core.
// From js/: npm run build:webgpu && npm run demo, then serve js/ (for example `npx serve .`) and open /demo/pen-correct/.
import { segment, CorrectionSession } from '../../dist/mindgrab.js'
import { Niivue, NVImage } from '@niivue/niivue'

const $ = (id) => document.getElementById(id)
const PEN_BRAIN = 2, PEN_NOT = 1                // NiiVue drawing palette: 1 red, 2 green
const state = { nv: null, input: null, name: '', session: null, strokes: [], lastBitmap: null, ras2nat: null, busy: false, refBytes: null, refName: '', ref: null, compare: null, comparing: false, view: 3 }

const setStatus = (msg, cls = '') => { const s = $('status'); s.textContent = msg; s.className = 'status ' + cls }
const setBar = (f) => { $('bar').style.width = (Math.max(0, Math.min(1, f)) * 100).toFixed(1) + '%' }
const log = (line) => { const el = $('log'); el.textContent += line + '\n'; el.scrollTop = el.scrollHeight }
const count = (m) => { let s = 0; for (let i = 0; i < m.length; i++) s += m[i]; return s }
const tick = () => new Promise((r) => setTimeout(r, 0))

const DIFF_CMAP = {
  R: [0, 0, 255, 255, 255, 255], G: [0, 0, 0, 0, 215, 215], B: [0, 0, 255, 255, 0, 0],
  A: [0, 0, 255, 255, 255, 255], I: [0, 63, 64, 191, 192, 255],
}
async function initViewer() {
  state.nv = new Niivue({ backColor: [0, 0, 0, 1], crosshairColor: [0.31, 0.7, 0.81, 1], isColorbar: false, penSize: 5, loadingText: 'Open a NIfTI file, or drop one here' })
  await state.nv.attachTo('gl')
  state.nv.setSliceType(state.nv.sliceTypeMultiplanar)
  state.nv.setDrawOpacity(0.75)
  // Disagreement with the hand label: 1 = extra (MindGrab says brain, label says not) magenta, 2 = missing yellow.
  state.nv.addColormap('handlabel-diff', DIFF_CMAP)
}

async function show(volBytes, name, mask) {
  const nv = state.nv
  while (nv.volumes.length) nv.removeVolume(nv.volumes[0])
  nv.addVolume(await NVImage.loadFromUrl({ url: volBytes.slice().buffer, name }))
  if (mask) await showMask(mask)
}
async function overlay(data, name, colormap, opacity, calMin, calMax, nv = state.nv) {
  const base = nv.volumes[0]
  const bytes = await NVImage.createNiftiArray([256, 256, 256], [1, 1, 1], Array.from(base.hdr.affine.flat()), 2, data)
  const ov = await NVImage.loadFromUrl({ url: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), name, colormap, opacity })
  ov.cal_min = calMin; ov.cal_max = calMax
  nv.addVolume(ov)
}
async function showMask(mask) {
  // mask: Uint8Array in the conformed grid, drawn on top of the conformed volume (same affine).
  const nv = state.nv
  for (let i = nv.volumes.length - 1; i >= 1; i--) nv.removeVolume(nv.volumes[i])
  const showDiff = state.ref && $('show-diff').checked
  await overlay(mask, 'mask.nii', 'blue', Number($('opacity').value) * (showDiff ? 0.5 : 1), 0.5, 1)
  if (showDiff) {
    const diff = new Uint8Array(mask.length)
    for (let v = 0; v < mask.length; v++) if (mask[v] !== state.ref[v]) diff[v] = mask[v] ? 1 : 2
    await overlay(diff, 'diff.nii', 'handlabel-diff', 0.9, 0, 2)   // 1 -> magenta, 2 -> yellow on the colormap above
  }
  updateRefStats(mask)
  if (state.comparing) await renderCompare()
}

function updateRefStats(mask) {
  if (!state.ref || !state.session) { $('r-ref').textContent = '—'; return }
  const o = CorrectionSession.dice(state.session.originalMask, state.ref)
  const c = CorrectionSession.dice(mask, state.ref)
  $('r-ref').textContent = `${(100 * o.dice).toFixed(2)}% → ${(100 * c.dice).toFixed(2)}%`
  $('r-wrong').textContent = `${c.differ.toLocaleString()} (${c.extra.toLocaleString()} extra, ${c.missing.toLocaleString()} missing)`
}

async function loadReference() {
  if (!state.session || !state.refBytes) return
  state.ref = await state.session.conformReference(state.refBytes)
  $('refinfo').textContent = state.refName
  $('show-diff').disabled = false; $('show-diff').checked = true
  await showMask(state.session.currentMask)
}

async function openBytes(bytes, name) {
  state.input = bytes; state.name = name; state.session = null
  setPenUI(false)
  await show(bytes, name)
  for (const id of ['r-infer', 'r-check', 'r-vol', 'r-strokes', 'r-update', 'r-changed', 'r-ref', 'r-wrong']) $(id).textContent = '—'
  state.ref = null; $('show-diff').disabled = true
  $('run').disabled = false
  setStatus('Ready. Press Skull-strip.', 'ok')
}

async function run() {
  if (state.busy || !state.input) return
  state.busy = true; $('run').disabled = true; setPenUI(false); setBar(0); $('log').textContent = ''
  try {
    const res = await segment(state.input, {
      model: 'mindgrab', correction: true, worker: false, backend: 'webgpu',
      onLog: (line) => { log(line); const m = /reproduces engine labels at (\d+)\/(\d+)/.exec(line); if (m) $('r-check').textContent = `${(100 * m[1] / m[2]).toFixed(3)}% of ${(+m[2]).toLocaleString()}` },
      onProgress: (e) => { setBar(e.progress ?? e.fraction ?? 0); if (e.message) setStatus(e.message) },
    })
    const s = state.session = res.correction
    state.strokes = []; state.lastBitmap = null
    await show(s.conformedImage(), 'conformed.nii', s.originalMask)
    const nv = state.nv
    nv.setDrawingEnabled(true); nv.drawBitmap.fill(0); nv.drawClearAllUndoBitmaps?.(); nv.refreshDrawing(true); nv.setDrawingEnabled(false)
    buildRasMap()
    $('r-infer').textContent = (res.elapsedMs / 1000).toFixed(2) + ' s'
    $('r-vol').textContent = (count(s.originalMask) / 1000).toFixed(1) + ' mL'
    $('r-strokes').textContent = '0'; $('r-update').textContent = '—'; $('r-changed').textContent = '0 voxels'
    setPenUI(true); setBar(1)
    if (state.refBytes) await loadReference()
    setStatus(state.ref ? 'Done. Yellow is brain MindGrab missed, magenta is extra. Paint over them.' : 'Done. Pick a pen and paint over a mistake.', 'ok')
  } catch (e) {
    console.error(e); setStatus('Skull-strip failed: ' + (e.message || e), 'err')
  } finally { state.busy = false; $('run').disabled = !state.input }
}

// NiiVue keeps the drawing in RAS voxel order; the session uses the conformed file's storage order.
function buildRasMap() {
  const v = state.nv.volumes[0], st = v.img2RASstep, s = v.img2RASstart, d = v.dimsRAS
  const map = new Int32Array(d[1] * d[2] * d[3]); let i = 0
  for (let z = 0; z < d[3]; z++) for (let y = 0; y < d[2]; y++) for (let x = 0; x < d[1]; x++) map[i++] = s[0] + x * st[0] + s[1] + y * st[1] + s[2] + z * st[2]
  state.ras2nat = map
}

// Voxels painted since the last update become new strokes, one per pen label.
function collectNewStrokes() {
  const bmp = state.nv.drawBitmap, last = state.lastBitmap, map = state.ras2nat
  const byLabel = { 0: [], 1: [] }
  for (let i = 0; i < bmp.length; i++) {
    const v = bmp[i]
    if (!v || (last && last[i] === v)) continue
    byLabel[v === PEN_BRAIN ? 1 : 0].push(map[i])
  }
  for (const label of [0, 1]) if (byLabel[label].length) state.strokes.push({ voxels: Int32Array.from(byLabel[label]), label })
  state.lastBitmap = bmp.slice()
}

async function update() {
  const s = state.session
  if (!s || state.busy) return
  state.busy = true; $('update').disabled = true
  try {
    collectNewStrokes()
    if (!state.strokes.length) { setStatus('Paint over a mistake first, using the Brain or Not brain pen.', 'err'); return }
    setStatus('Refitting the final layer…'); await tick()
    const mlp = $('head-mlp').checked
    if (mlp) { setStatus('Refitting the nonlinear head (this can take 10 to 30 seconds)…'); await tick() }
    // The nonlinear head always applies everywhere and sets its own anchor strength as strokes accumulate.
    const r = s.update(state.strokes, mlp
      ? { head: 'mlp', scope: 'everywhere', confirmUnpainted: $('confirm').checked }
      : { scope: $('scope-local').checked ? 'local' : 'everywhere', confirmUnpainted: $('confirm').checked, anchorWeight: Number($('strength').value) })
    await showMask($('show-orig').checked ? s.originalMask : r.mask)
    $('r-vol').textContent = (count(r.mask) / 1000).toFixed(1) + ' mL'
    $('r-strokes').textContent = `${r.paintedVoxels.toLocaleString()} painted, ${r.confirmedVoxels.toLocaleString()} confirmed`
    $('r-update').textContent = (r.elapsedMs / 1000).toFixed(2) + ' s, ' + (mlp ? 'nonlinear' : $('scope-local').checked ? 'near strokes' : 'everywhere')
    $('r-changed').textContent = r.changedVoxels.toLocaleString() + ' voxels'
    $('save').disabled = false
    setStatus('Updated. Check neighboring slices, then paint where it is still wrong.', 'ok')
  } catch (e) { console.error(e); setStatus('Update failed: ' + (e.message || e), 'err') }
  finally { state.busy = false; $('update').disabled = !state.session }
}

async function resetAll() {
  const s = state.session
  if (!s) return
  const nv = state.nv
  nv.drawBitmap.fill(0); nv.refreshDrawing(true)
  state.strokes = []; state.lastBitmap = null
  await showMask(s.reset())
  $('r-vol').textContent = (count(s.originalMask) / 1000).toFixed(1) + ' mL'
  $('r-strokes').textContent = '0'; $('r-update').textContent = '—'; $('r-changed').textContent = '0 voxels'
  setStatus('Back to the original mask.', 'ok')
}

// Compare 3-up: hand label, MindGrab's original mask and the corrected mask on the same slice, crosshairs linked.
async function ensureCompareViewers() {
  if (state.compare) return state.compare
  const opts = { backColor: [0, 0, 0, 1], crosshairColor: [0.31, 0.7, 0.81, 1], isColorbar: false, show3Dcrosshair: true }
  const views = []
  for (const id of ['gl-ref', 'gl-orig', 'gl-corr']) { const v = new Niivue(opts); await v.attachTo(id); v.addColormap('handlabel-diff', DIFF_CMAP); views.push(v) }
  for (const v of views) v.broadcastTo(views.filter((o) => o !== v), { '2d': true, '3d': true })
  return (state.compare = views)
}
async function renderCompare() {
  const s = state.session
  if (!s) return
  const views = await ensureCompareViewers()
  const img = s.conformedImage(), op = Number($('opacity').value), diffOn = state.ref && $('show-diff').checked
  const masks = [state.ref, s.originalMask, s.currentMask]
  const crosshair = state.nv.scene.crosshairPos.slice()
  for (let k = 0; k < 3; k++) {
    const v = views[k]
    while (v.volumes.length) v.removeVolume(v.volumes[0])
    v.addVolume(await NVImage.loadFromUrl({ url: img.slice().buffer, name: 'conformed.nii' }))
    const m = masks[k]
    if (!m) continue
    await overlay(m, 'mask.nii', 'blue', op * (diffOn && k ? 0.5 : 1), 0.5, 1, v)
    if (diffOn && k) {
      const diff = new Uint8Array(m.length)
      for (let i = 0; i < m.length; i++) if (m[i] !== state.ref[i]) diff[i] = m[i] ? 1 : 2
      await overlay(diff, 'diff.nii', 'handlabel-diff', 0.9, 0, 2, v)
    }
    v.setSliceType(state.view === 3 ? v.sliceTypeCoronal : state.view)
    v.scene.crosshairPos = crosshair.slice(); v.drawScene()
  }
  const vol = (m) => (count(m) / 1000).toFixed(1) + ' mL'
  $('cap-ref').textContent = state.ref ? vol(state.ref) : 'Open a hand label to fill this panel'
  const d = (m) => (state.ref ? `Dice ${(100 * CorrectionSession.dice(m, state.ref).dice).toFixed(2)}% · ` : '') + vol(m)
  $('cap-orig').textContent = d(s.originalMask)
  $('cap-corr').textContent = d(s.currentMask) + (s.currentMask === s.originalMask ? ' (no update yet)' : '')
}
async function setCompare(on) {
  state.comparing = on
  $('compare-btn').setAttribute('aria-pressed', String(on))
  $('compare').hidden = !on; $('gl').style.visibility = on ? 'hidden' : 'visible'
  $('viewer').classList.toggle('comparing', on)
  if (on) { setPen('off'); await renderCompare(); for (const v of state.compare) v.resizeListener() }
  else { state.nv.resizeListener(); state.nv.drawScene() }
  for (const id of ['pen-add', 'pen-remove']) $(id).disabled = on || !state.session
}

function saveMask() {
  const s = state.session
  if (!s) return
  const blob = new Blob([s.nativeMask()], { type: 'application/octet-stream' })
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: state.name.replace(/\.nii(\.gz)?$/, '') + '_mask_corrected.nii' })
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000)
}

function setPenUI(on) {
  for (const id of ['pen-add', 'pen-remove', 'update', 'undo', 'reset']) $(id).disabled = !on
  $('compare-btn').disabled = !on
  if (!on && state.comparing) setCompare(false)
  if (!on) { setPen('off'); $('save').disabled = true }
}
function setPen(mode) {
  const nv = state.nv
  if (!nv) return
  for (const [id, m] of [['pen-off', 'off'], ['pen-add', 'add'], ['pen-remove', 'remove']]) $(id).setAttribute('aria-pressed', String(m === mode))
  if (mode === 'off') { nv.setDrawingEnabled(false); return }
  nv.setDrawingEnabled(true); nv.opts.penSize = Number($('pensize').value)
  nv.setPenValue(mode === 'add' ? PEN_BRAIN : PEN_NOT, $('filled').checked)
}
const currentPen = () => ($('pen-add').getAttribute('aria-pressed') === 'true' ? 'add' : $('pen-remove').getAttribute('aria-pressed') === 'true' ? 'remove' : 'off')

async function openFile(f) {
  if (!f || state.busy) return
  $('fileinfo').textContent = `${f.name} (${(f.size / 1e6).toFixed(1)} MB, stays on this device)`
  state.refBytes = null; $('refinfo').textContent = 'None. Open one to compare and to see where MindGrab disagrees.'
  try { await openBytes(new Uint8Array(await f.arrayBuffer()), f.name) } catch (e) { setStatus(`Could not read ${f.name}: ${e.message}`, 'err') }
}

$('file').addEventListener('change', (e) => openFile(e.target.files[0]))
$('reffile').addEventListener('change', async (e) => {
  const f = e.target.files[0]
  if (!f) return
  state.refBytes = new Uint8Array(await f.arrayBuffer()); state.refName = f.name
  $('refinfo').textContent = f.name + (state.session ? '' : ' (applied after Skull-strip)')
  try { await loadReference() } catch (err) { setStatus('Could not read the hand label: ' + err.message, 'err') }
})
$('show-diff').addEventListener('change', () => { const s = state.session; if (s) showMask($('show-orig').checked ? s.originalMask : s.currentMask) })
$('run').addEventListener('click', run)
$('update').addEventListener('click', update)
$('undo').addEventListener('click', () => state.nv?.drawUndo())
$('reset').addEventListener('click', () => resetAll().catch((e) => setStatus(e.message, 'err')))
$('save').addEventListener('click', saveMask)
$('pen-off').addEventListener('click', () => setPen('off'))
$('pen-add').addEventListener('click', () => setPen('add'))
$('pen-remove').addEventListener('click', () => setPen('remove'))
$('filled').addEventListener('change', () => setPen(currentPen()))
$('pensize').addEventListener('input', (e) => { $('pensize-v').textContent = e.target.value; if (state.nv) state.nv.opts.penSize = Number(e.target.value) })
$('opacity').addEventListener('input', (e) => { for (const nv of [state.nv, ...(state.compare || [])]) if (nv) for (let i = 1; i < nv.volumes.length; i++) nv.setOpacity(i, Number(e.target.value)) })
$('show-orig').addEventListener('change', (e) => { const s = state.session; if (s) showMask(e.target.checked ? s.originalMask : s.currentMask) })
document.querySelectorAll('.viewbar button[data-view]').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('.viewbar button[data-view]').forEach((o) => o.setAttribute('aria-pressed', String(o === b)))
  state.view = Number(b.dataset.view)
  state.nv?.setSliceType(state.view)
  if (state.compare) for (const v of state.compare) v.setSliceType(state.view === 3 ? v.sliceTypeCoronal : state.view)
}))
$('compare-btn').addEventListener('click', () => setCompare(!state.comparing).catch((e) => setStatus('Compare failed: ' + e.message, 'err')))
const viewer = $('viewer')
viewer.addEventListener('dragover', (e) => e.preventDefault())
viewer.addEventListener('drop', (e) => { e.preventDefault(); openFile(e.dataTransfer.files[0]) })

// Optional sample: a host can set window.PEN_SAMPLE = { url, file, label, maskUrl, maskFile } before this
// module runs, or pass ?scan=<url>[&label=<hand-label url>] (paths relative to this page).
{
  const q = new URLSearchParams(location.search), scan = q.get('scan'), ref = q.get('label')
  if (scan && !window.PEN_SAMPLE) {
    const base = (u) => u.split('/').pop()
    window.PEN_SAMPLE = { url: scan, file: base(scan), label: base(scan) + (ref ? ', with its hand label' : ''), maskUrl: ref || undefined, maskFile: ref ? base(ref) : undefined }
  }
}
if (window.PEN_SAMPLE) {
  $('sample').hidden = false
  $('sample').addEventListener('click', async () => {
    const { url, file, label, maskUrl, maskFile } = window.PEN_SAMPLE
    $('fileinfo').textContent = label || file
    try {
      setStatus('Loading sample…')
      if (maskUrl) { state.refBytes = new Uint8Array(await (await fetch(maskUrl)).arrayBuffer()); state.refName = maskFile || 'hand label'; $('refinfo').textContent = state.refName + ' (applied after Skull-strip)' }
      await openBytes(new Uint8Array(await (await fetch(url)).arrayBuffer()), file)
    } catch (e) { setStatus('Could not load the sample: ' + e.message, 'err') }
  })
}

initViewer().then(() => setStatus('Open a NIfTI file to begin.', 'ok')).catch((e) => setStatus('Viewer failed to start: ' + e.message, 'err'))
