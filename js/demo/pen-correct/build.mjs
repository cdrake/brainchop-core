// Bundles the demo (NiiVue included) into demo/pen-correct/main.bundle.js.
// The library stays external so dist/mindgrab.js finds its model weights next to itself.
import { build } from 'esbuild'
import { fileURLToPath } from 'node:url'
const here = (p) => fileURLToPath(new URL(p, import.meta.url))
await build({
  entryPoints: [here('./main.js')],
  outfile: here('./main.bundle.js'),
  bundle: true,
  format: 'esm',
  target: 'es2022',
  external: ['../../dist/*'],
  logLevel: 'info',
})
