
// Fixture üretici: gerçek ölçüm JSON'larından kişisel alanları temizleyip fixture yazar.
const fs = require('fs');
const path = require('path');
const os = require('os');
const KULLANICI = path.basename(os.homedir());
const LAB = "D:\\AI_Cluster\\Games\\_gecici\\rtx3060-gpu-unlock-lab\\";
const OUT = path.join(LAB, 'gpuqa', 'fixtures');

function scrub(o) {
  if (Array.isArray(o)) return o.map(scrub);
  if (o && typeof o === 'object') {
    const r = {};
    for (const [k, v] of Object.entries(o)) {
      if (k === 'hostname') continue;
      if (k === 'dlls' && v && typeof v === 'object') {
        const d = {};
        for (const [dk, dv] of Object.entries(v)) d[dk] = path.basename(String(dv));
        r[k] = d; continue;
      }
      if (k === 'search_dirs_denenen') continue;
      r[k] = scrub(v);
    }
    return r;
  }
  if (typeof o === 'string') {
    if (o.includes('C:\\Users') || (KULLANICI && o.includes(KULLANICI))) return '<redacted>';
    return o;
  }
  return o;
}

function build(srcRel, outName, note) {
  const src = path.join(LAB, srcRel);
  const j = JSON.parse(fs.readFileSync(src, 'utf8'));
  const s = scrub(j);
  s.fixture_note = note;
  s.fixture_source_file = path.basename(src);
  fs.writeFileSync(path.join(OUT, outName), JSON.stringify(s, null, 2) + '\n', 'utf8');
  console.log('  ' + outName.padEnd(26) + ' <- ' + path.basename(src) + '  (' + (j.results || []).length + ' yol)');
}

fs.mkdirSync(OUT, { recursive: true });
console.log('FIXTURE URETIMI:');
build('work-chatgpt-ready-20261031\\evidence\\benchmark\\benchmark_baseline_stok-on-baseline-20261031_20261031-024523.json',
      'stock.json',
      'Stock (pre-unlock) GEMM run, RTX 3060. Hostname and local DLL paths redacted. provenance=measured.');
build('results\\benchmark_baseline_unlock-tam_20261113-134357.json',
      'unlocked.json',
      'Post-unlock GEMM run, same machine. Hostname and local DLL paths redacted. provenance=measured.');
build('results\\benchmark_baseline_stok_20261028-034403.json',
      'corrupt_impossible.json',
      'Intentionally kept INVALID run: fp16_fp16acc reports ~1396 TFLOPS, physically impossible on this GPU. Used as a negative test.');
console.log('bitti.');
