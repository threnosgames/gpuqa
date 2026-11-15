# gpuqa — GPU benchmark kanıtlarını bağımsız doğrulama aracı

[![ci](https://github.com/threnosgames/gpuqa/actions/workflows/ci.yml/badge.svg)](https://github.com/threnosgames/gpuqa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)

Bir GPU hızlanma iddiasını ("unlock sonrası 2× hızlandı") **kanıt dosyasından yeniden
hesaplayarak** denetleyen küçük, bağımsız bir araç. Sıfır bağımlılık (yalnız Python standart
kütüphanesi).

> **Bu proje bir GPU unlock aracı değildir.** Hiçbir donanıma yazmaz, sürücü yüklemez, GPU
> register'ı okumaz. Yalnız **ölçüm JSON dosyalarını** okur ve matematiğini denetler.

## Neden var

Bir hızlanma iddiasını doğrulamak için üç şey gerekir:

1. **Aritmetik doğru mu?** TFLOPS = FLOP / süre. Bu hesap dosyada yanlış yazılmış olabilir.
2. **Değer fiziksel olarak mümkün mü?** Bir RTX 3060 ~51 TFLOPS Tensor tepesine sahiptir;
   dosyada 1396 TFLOPS yazıyorsa o ölçüm bozuktur ve sessizce yayına girebilir.
3. **Etki ayırt edici mi?** Gerçek bir unlock yalnız FP32-biriktirmeli Tensor yollarını
   hızlandırır; **kontrol yolları düz kalmalıdır**. Saat artışı veya ölçüm gürültüsü ise
   beş yolu birlikte kaydırır. Kontroller düz kalmıyorsa iddia zayıftır.

gpuqa bu üç kontrolü otomatikleştirir ve her sayıyı hangi dosyadan aldığını gösterir.

## Kurulum

    python -m pip install -e .

Python 3.9+ yeterli. Harici paket gerekmez.

## Kullanım

### 1. Bir ölçüm dosyasını denetle

    python -m gpuqa validate fixtures/stock.json

Temiz dosya için çıkış kodu **0**, sorun bulursa **1**. Aritmetik uyuşmazlığı, fiziksel olarak
imkânsız TFLOPS ve zayıf NVML örneklemesi ayrı ayrı raporlanır.

### 2. TFLOPS'u sıfırdan hesapla

    python -m gpuqa recompute fixtures/unlocked.json

    yol               rol              ms   JSON TF  yeniden TF     fark
    fp16_fp32acc      primary       3.067     44.81       44.81   +0.002
    fp16_fp16acc      control       2.829     48.58       48.58   +0.002

### 3. Stok ve unlock koşumlarını karşılaştır

    python -m gpuqa compare --stok fixtures/stock.json --unlock fixtures/unlocked.json

Markdown rapor üretir: yol bazında oranlar, kontrol gruplarının durumu, "ayırt edici mi"
hükmü ve uyaranlar (ortam farkı, farklı boot vb.).

Birden fazla unlock koşumu verilebilir:

    python -m gpuqa compare --stok fixtures/stock.json --unlock fixtures/unlocked.json --unlock fixtures/unlocked.json

JSON çıktısı için: `--json-out sonuc.json`

## Kontrol grubu mantığı

| Yol türü | Örnek | Unlock'tan beklenen |
|---|---|---|
| `primary` (FP32 biriktirmeli) | fp16_fp32acc, bf16_fp32acc, tf32 | **belirgin artış** |
| `control` | fp16_fp16acc, fp32 | **düz kalmalı** |

`discriminates()` fonksiyonu şu hükmü verir: *tüm primary yolları en az 1.3× yükselmiş VE
tüm kontrol yolları ±%10 içinde düz kalmış*. Aksi halde "ayırt edici değil" der.

Bu, "GPU saatim arttı" veya "ölçüm gürültüsü" açıklamalarını dışlar.

## JSON şeması

`schema/benchmark.schema.json` (JSON Schema 2020-12). Zorunlu üst düzey alanlar:
`provenance`, `tool`, `tool_version`, `label`, `timestamp`, `protocol`, `results`.

Her `results[]` kaydı: `ad`, `rol` (`primary`/`control`), `flop`, `sure_ms.medyan`,
`tflops.medyan`.

`provenance` alanı `measured` / `fixture` / `simulated` olabilir. **Gerçek raporlarda yalnız
`measured` kabul edilmelidir.**

## Fixture'lar

| Dosya | İçerik |
|---|---|
| `fixtures/stock.json` | RTX 3060, unlock öncesi gerçek ölçüm (5 yol) |
| `fixtures/unlocked.json` | Aynı makine, unlock sonrası gerçek ölçüm (5 yol) |
| `fixtures/corrupt_impossible.json` | **Kasıtlı bozuk**: 1396 TFLOPS. Negatif test için |

Fixture'lar gerçek ölçümlerdir; hostname ve yerel DLL yolları temizlenmiştir.
Üretici betik: `tools/make-fixtures.js`.

Bu örnekte stok koşumu 300, unlock koşumu 30 iterasyon kullanır. Araç protokol
farkını bildirir. Eş protokollü yeniden hesaplamada FP16/FP32acc 1,63× ve
BF16/FP32acc 1,80× bulundu. TF32 için eş protokollü stok ölçümü eksik.
[Özgün ölçümler ve takip kaydı](https://github.com/physicsdolphin/nv-uefi-unlocker/issues/238).

| Yol | Stok | Unlock | Oran |
|---|---:|---:|---|
| fp16_fp32acc | 25.83 | 44.81 | ×1.735 |
| bf16_fp32acc | 25.57 | 49.37 | ×1.931 |
| tf32 | 12.26 | 25.08 | ×2.045 |
| fp16_fp16acc (kontrol) | 47.89 | 48.58 | ×1.014 |
| fp32 (kontrol) | 7.85 | 8.00 | ×1.019 |

## Testler

    python -m unittest discover -s tests -v

58 test: yükleme/şema, yeniden hesap, makulluk, karşılaştırma, kontrol grubu mantığı,
rapor üretimi ve kişisel veri temizliği.

## Neyi yapmaz

- Donanıma yazmaz, GPU register'ı okumaz, sürücü yüklemez.
- Ölçüm **yapmaz**; yalnız var olan ölçüm dosyalarını denetler.
- Vendor firmware, imza, USB imajı veya özel anahtar **içermez**.
- Bir unlock'un kalıcı olduğunu kanıtlamaz; yalnız verilen koşumların matematiğini denetler.
- Oyun FPS'i veya LLM token/s hızını ölçmez.

## Yöntem sınırları

- **Oturum kimliği:** Araç koşum tarihlerini karşılaştırır. Aynı tarihte birden çok
  açılış gerçekleşebileceği için oturum kimliği ayrıca doğrulanmalıdır.
- **NVML örneklemesi:** Saat/güç ortalamaları az örnekle güvenilmez. Araç örnek sayısı eşiğin
  altındaysa uyarır.
- **Ortam eşleşmesi:** Sürücü, VBIOS veya GPU adı farklıysa uyarır; ama CPU, RAM, arka plan
  yükü gibi faktörleri göremez.
- **TF32 tek referans:** Bir stok baseline'da tf32 yolu yoksa oran hesaplanamaz; araç bunu
  "yalnız unlock'ta olan yollar" olarak listeler.

## Lisans

MIT — bkz. LICENSE.

---

## Usage and Methodology (English)

**gpuqa does not measure anything.** It reads already-captured GPU GEMM benchmark
JSON files and audits their arithmetic, plausibility and comparison logic. It
never touches hardware, loads a driver, reads GPU registers, or runs a kernel.
Zero third-party dependencies (Python standard library only).

### Why it exists

A speed-up claim ("unlock gave 2x") is only defensible if three things hold:

1. **The arithmetic is right** — TFLOPS = FLOP / time. It can be misreported.
2. **The numbers are physically plausible** — an RTX 3060 cannot produce 1396 TFLOPS.
3. **The comparison is fair** — control paths must stay flat, and stock/unlock runs
   must share protocol, driver, VBIOS and boot.

gpuqa checks all three and refuses to reduce a result to a single flattering ratio.

### Install and run

    git clone https://github.com/threnosgames/gpuqa
    cd gpuqa
    python -m gpuqa validate  fixtures/stock.json
    python -m gpuqa recompute fixtures/unlocked.json
    python -m gpuqa compare   --stok fixtures/stock.json --unlock fixtures/unlocked.json

No installation step is required: every subcommand runs from the repository root
with the standard library alone. Python 3.9, 3.11 and 3.12 are tested in CI.

### Commands

| Command | Purpose |
|---|---|
| `validate <file...>` | Schema, arithmetic and plausibility checks. Exit 1 on any real problem. |
| `recompute <file>` | Recompute TFLOPS from `flop` and `sure_ms.medyan` and show the delta. |
| `compare --stok <f> --unlock <f>` | Ratio table, control-path verdict, discriminative verdict. |

### Key options

| Option | Effect |
|---|---|
| `--stok` (repeatable) | Supply two or more stock baselines. Ratios are computed as a full cross-product and reported as a min–max range. |
| `--unlock` (repeatable) | Supply one or more unlocked runs. |
| `--control-tolerance X` | Threshold for "control path stayed flat". A control ratio outside 1 ± X is reported as DEVIATED and destroys the discriminative verdict. The effective value is printed in the report. |
| `validate --strict` | Fail (exit 1) when `provenance` is not `measured`. |
| `--allow-non-measured` | `compare` refuses non-`measured` input by default; this overrides it and keeps the warning visible. |

### Provenance is enforced, not just recorded

Every measurement file carries `provenance`: `measured`, `fixture` or `simulated`.
`validate` warns on anything that is not `measured` and fails under `--strict`.
`compare` **refuses to run** on non-`measured` input unless `--allow-non-measured`
is passed, and the report always carries the warning. This makes it hard to pass
synthetic data off as a real measurement.

### Warnings that matter

gpuqa emits an explicit warning when the two sides are not comparable:

- stock and unlocked runs come from **different boots/dates**
- **different driver**, **VBIOS** or GPU name
- **different `protocol.size` / `protocol.iters` / `protocol.warmup`**
  — a different iteration count changes thermal and power-throttle behaviour and
  can shift ratios on its own
- **fewer than 10 NVML samples** — clock and power averages are then indicative only

These are reported, never silently swallowed. A comparison with warnings is still
printed with its warnings. Capture dates alone cannot identify a boot session.

### Report output

`compare` writes UTF-8 Markdown to stdout and, with `--json-out PATH`, a
machine-readable JSON summary that includes every stock value, the median and the
ratio range, plus the effective control tolerance.

### Scope and limits

- Scope is **GEMM benchmark JSON only**. LLM token-rate data uses a different shape
  and is out of scope for the GEMM schema by design.
- It cannot verify that a measurement was honestly produced — only that it is
  internally consistent, physically plausible and fairly compared.
- It does not measure, does not benchmark, and does not modify any system.
