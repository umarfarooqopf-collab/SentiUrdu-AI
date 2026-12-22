// Checks that web/model.mjs cleans text and predicts exactly like the Python pipeline.
// Usage: node scripts/check_web_model.mjs <fixture.json>
// The fixture comes from: python scripts/export_web_model.py --fixture <fixture.json>
import { readFileSync } from 'node:fs';
import { createModel } from '../web/model.mjs';

const fixturePath = process.argv[2];
if (!fixturePath) {
  console.error('Usage: node scripts/check_web_model.mjs <fixture.json>');
  process.exit(2);
}
const model = createModel(JSON.parse(readFileSync(new URL('../web/model.json', import.meta.url), 'utf8')));
const fixture = JSON.parse(readFileSync(fixturePath, 'utf8'));

let cleanMismatches = 0;
let predMismatches = 0;
const examples = [];
const start = Date.now();
fixture.raw_text.forEach((raw, i) => {
  const result = model.predict(raw);
  if (result.cleaned !== fixture.clean_text[i]) {
    cleanMismatches++;
    if (examples.length < 5) examples.push({ raw, python: fixture.clean_text[i], js: result.cleaned });
  }
  if (result.label !== fixture.python_pred[i]) predMismatches++;
});

const n = fixture.raw_text.length;
console.log(`Checked ${n} test tweets in ${((Date.now() - start) / 1000).toFixed(1)}s`);
console.log(`Cleaned text differs from Python: ${cleanMismatches}`);
console.log(`Prediction differs from Python:   ${predMismatches}`);
for (const e of examples) console.log(JSON.stringify(e));
process.exit(cleanMismatches || predMismatches ? 1 : 0);
