# MindGrab pen-correction demo (preview)

Static build of `js/demo/pen-correct/` from the `feat/pen-correction` branch of
[cdrake/brainchop-core](https://github.com/cdrake/brainchop-core), served by
GitHub Pages for review before a pull request to neuroneural/brainchop-core.
Needs a browser with WebGPU (recent Chrome or Edge, Safari 26+).

Sample: subject A00055763 from the NFBS repository (Puccio et al., "The
preprocessed connectomes project repository of manually corrected
skull-stripped T1-weighted anatomical MRI data", GigaScience 2016), a
de-identified T1w scan with its hand-corrected brain mask.

Rebuild from `js/` with `npm run build:webgpu && npm run demo`, then copy
`demo/pen-correct/{index.html,main.bundle.js}`, `dist/{mindgrab.js,worker-mindgrab.js}`
and `dist/models/mindgrab.bin` here.
