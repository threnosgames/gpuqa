# gpuqa — GPU benchmark kanıtlarını bağımsız doğrulama aracı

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

`fixtures/stock.json` + `fixtures/unlocked.json` ile araç şu sonucu verir:

| Yol | Stok | Unlock | Oran |
|---|---:|---:|---|
| fp16_fp32acc | 25.83 | 44.81 | ×1.735 |
| bf16_fp32acc | 25.57 | 49.37 | ×1.931 |
| tf32 | 12.26 | 25.08 | ×2.045 |
| fp16_fp16acc (kontrol) | 47.89 | 48.58 | ×1.014 |
| fp32 (kontrol) | 7.85 | 8.00 | ×1.019 |

## Testler

    python -m unittest discover -s tests -v

30 test: yükleme/şema, yeniden hesap, makulluk, karşılaştırma, kontrol grubu mantığı,
rapor üretimi ve kişisel veri temizliği.

## Neyi yapmaz

- Donanıma yazmaz, GPU register'ı okumaz, sürücü yüklemez.
- Ölçüm **yapmaz**; yalnız var olan ölçüm dosyalarını denetler.
- Vendor firmware, imza, USB imajı veya özel anahtar **içermez**.
- Bir unlock'un kalıcı olduğunu kanıtlamaz; yalnız verilen koşumların matematiğini denetler.
- Oyun FPS'i veya LLM token/s hızını ölçmez.

## Yöntem sınırları

- **Aynı boot şartı:** Unlock geri alınamadığı için stok ve unlock ölçümleri genellikle farklı
  boot'lara aittir. Araç bunu tespit eder ve uyarır (`same_boot`), düzeltemez.
- **NVML örneklemesi:** Saat/güç ortalamaları az örnekle güvenilmez. Araç örnek sayısı eşiğin
  altındaysa uyarır.
- **Ortam eşleşmesi:** Sürücü, VBIOS veya GPU adı farklıysa uyarır; ama CPU, RAM, arka plan
  yükü gibi faktörleri göremez.
- **TF32 tek referans:** Bir stok baseline'da tf32 yolu yoksa oran hesaplanamaz; araç bunu
  "yalnız unlock'ta olan yollar" olarak listeler.

## Lisans

MIT — bkz. LICENSE.
