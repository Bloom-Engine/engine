// UTF-8 end to end (issue 145): files named and filled in Thai, Japanese, Arabic and with emoji,
// through Perry's FFI, writeFile, fileExists, readFile and measureText on a native build.
// Build with `perry compile examples/utf8-roundtrip/main.ts -o <dir>/utf8-roundtrip` and run it
// from a writable directory: it prints one line per sample and "UTF8 PASS" or "UTF8 FAIL n".
import { initWindow, closeWindow, writeFile, readFile, fileExists, measureText } from '@bloomengine/engine';

const samples = ['ภาษาไทย', '日本語のテキスト', 'العربية', 'héllo 🌸 ✓'];
let failures = 0;
initWindow(320, 180, 'utf8 ' + samples[0]);
for (let i = 0; i < samples.length; i++) {
  const s = samples[i];
  const path = s + '-' + i + '.txt';
  const text = s + '\n' + s;
  const wrote = writeFile(path, text);
  const exists = fileExists(path);
  const back = readFile(path);
  const same = back === text;
  const width = measureText(s, 20);
  console.log('UTF8 ' + i + ': wrote ' + wrote + ' exists ' + exists + ' same ' + same +
    ' length ' + back.length + ' (' + text.length + ' wanted) width ' + width);
  if (!wrote || !exists || !same || !(width > 0)) failures++;
}
console.log(failures === 0 ? 'UTF8 PASS' : 'UTF8 FAIL ' + failures);
closeWindow();
