import { cpSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const source = fileURLToPath(new URL('../node_modules/pdfjs-dist/', import.meta.url));
const target = fileURLToPath(new URL('../public/pdfjs/', import.meta.url));
mkdirSync(target, {recursive:true});
for (const directory of ['cmaps', 'standard_fonts', 'wasm']) {
  cpSync(`${source}/${directory}`, `${target}/${directory}`, {recursive:true});
}
