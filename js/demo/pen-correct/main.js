// MindGrab pen-correction demo for @brainchop/core.
// From js/: npm run build:webgpu && npm run demo, then serve js/ (for example `npx serve .`) and open /demo/pen-correct/.
import { segment } from '../../dist/mindgrab.js'
import { Niivue, NVImage } from '@niivue/niivue'

const $ = (id) => document.getElementById(id)
const PEN_BRAIN = 2, PEN_NOT = 1                // NiiVue drawing palette: 1 red, 2 green
const state = { nv: null, input: null, name: '', session: null, strokes: [], lastBitmap: null, ras2nat: null, busy: false }

const setStatus = (msg, cls = '') => { const s = $('status'); s.textContent = msg; s.className = 'status ' + cls }
const setBar = (f) => { $('bar').style.width = (Math.max(0, Math.min(1, f)) * 100).toFixed(1) + '%' }
const log = (line) => { const el = $('log'); el.textContent += line + '\n'; el.scrollTop = el.scrollHeight }
const count = (m) => { let s = 0; for (let i = 0; i < m.length; i++) s += m[i]; return s }
const tick = () => new Promise((r) => setTimeout(r, 0))

async function initViewer() {
  state.nv = new Niivue({ backColor: [0, 0, 0, 1], crosshairColor: [0.31, 0.7, 0.81, 1], isColorbar: false, penSize: 5, loadingText: 'Open a NIfTI file, or drop one here' })
  await state.nv.attachTo('gl')
  state.nv.setSliceType(state.nv.sliceTypeMultiplanar)
  state.nv.setDrawOpacity(0.75)
}

async function show(volBytes, name, mask) {
  const nv = state.nv
  while (nv.volumes.length) nv.removeVolume(nv.volumes[0])
  nv.addVolume(await NVImage.loadFromUrl({ url: volBytes.slice().buffer, name }))
  if (mask) await showMask(mask)
}
async function showMask(mask) {
  // mask: Uint8Array in the conformed grid, drawn on top of the conformed volume (same affine).
  const nv = state.nv
  for (let i = nv.volumes.length - 1; i >= 1; i--) nv.removeVolume(nv.volumes[i])
  const base = nv.volumes[0]
  const bytes = await NVImage.createNiftiArray([256, 256, 256], [1, 1, 1], Array.from(base.hdr.affine.flat()), 2, mask)
  const ov = await NVImage.loadFromUrl({ url: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), name: 'mask.nii', colormap: 'blue', opacity: Number($('opacity').value) })
  ov.cal_min = 0.5; ov.cal_max = 1
  nv.addVolume(ov)
}

async function openBytes(bytes, name) {
  state.input = bytes; state.name = name; state.session = null
  setPenUI(false)
  await show(bytes, name)
  for (const id of ['r-infer', 'r-check', 'r-vol', 'r-strokes', 'r-update', 'r-changed']) $(id).textContent = '—'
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
    setStatus('Done. Pick a pen and paint over a mistake.', 'ok')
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
    const r = s.update(state.strokes, { scope: $('scope-local').checked ? 'local' : 'everywhere' })
    await showMask($('show-orig').checked ? s.originalMask : r.mask)
    $('r-vol').textContent = (count(r.mask) / 1000).toFixed(1) + ' mL'
    $('r-strokes').textContent = `${r.paintedVoxels.toLocaleString()} painted, ${r.confirmedVoxels.toLocaleString()} confirmed`
    $('r-update').textContent = (r.elapsedMs / 1000).toFixed(2) + ' s, ' + ($('scope-local').checked ? 'near strokes' : 'everywhere')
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

function saveMask() {
  const s = state.session
  if (!s) return
  const blob = new Blob([s.nativeMask()], { type: 'application/octet-stream' })
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: state.name.replace(/\.nii(\.gz)?$/, '') + '_mask_corrected.nii' })
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000)
}

function setPenUI(on) {
  for (const id of ['pen-add', 'pen-remove', 'update', 'undo', 'reset']) $(id).disabled = !on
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
  try { await openBytes(new Uint8Array(await f.arrayBuffer()), f.name) } catch (e) { setStatus(`Could not read ${f.name}: ${e.message}`, 'err') }
}

$('file').addEventListener('change', (e) => openFile(e.target.files[0]))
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
$('opacity').addEventListener('input', (e) => { const nv = state.nv; if (nv) for (let i = 1; i < nv.volumes.length; i++) nv.setOpacity(i, Number(e.target.value)) })
$('show-orig').addEventListener('change', (e) => { const s = state.session; if (s) showMask(e.target.checked ? s.originalMask : s.currentMask) })
document.querySelectorAll('.viewbar button').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('.viewbar button').forEach((o) => o.setAttribute('aria-pressed', String(o === b)))
  state.nv?.setSliceType(Number(b.dataset.view))
}))
const viewer = $('viewer')
viewer.addEventListener('dragover', (e) => e.preventDefault())
viewer.addEventListener('drop', (e) => { e.preventDefault(); openFile(e.dataTransfer.files[0]) })

// Optional sample: a host can set window.PEN_SAMPLE = { url, file, label } before this module runs.
if (window.PEN_SAMPLE) {
  $('sample').hidden = false
  $('sample').addEventListener('click', async () => {
    const { url, file, label } = window.PEN_SAMPLE
    $('fileinfo').textContent = label || file
    try {
      setStatus('Loading sample…')
      await openBytes(new Uint8Array(await (await fetch(url)).arrayBuffer()), file)
    } catch (e) { setStatus('Could not load the sample: ' + e.message, 'err') }
  })
}

initViewer().then(() => setStatus('Open a NIfTI file to begin.', 'ok')).catch((e) => setStatus('Viewer failed to start: ' + e.message, 'err'))
