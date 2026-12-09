# RTX 3090 fixture testleri: gercek olcum, kisisel veri temizligi, ayirt edici hukum.
"""Tests for the RTX 3090 (GA102) fixtures added in 0.2.1."""

import json
import unittest
from pathlib import Path

from gpuqa.compare import compare, discriminates
from gpuqa.model import check_arithmetic, check_plausibility, load_benchmark

KOK = Path(__file__).resolve().parent.parent
D = KOK / "fixtures" / "rtx3090"
STOK = D / "stock.json"
UNLOCKS = [D / "unlocked-set2.json", D / "unlocked-set3.json"]
IKIKART_3090 = D / "unlocked-twocard.json"
IKIKART_3060 = KOK / "fixtures" / "rtx3060-ikikart" / "unlocked.json"
STOK_3060 = KOK / "fixtures" / "stock.json"
HEPSI = [STOK, *UNLOCKS, IKIKART_3090, IKIKART_3060]

# RTX 3090 yogun FP16 Tensor tepesi ~142 TF; 100 TF varsayilan esigi bu kart icin dar.
MAX_3090 = 285.0


class TestRtx3090(unittest.TestCase):
    def test_hepsi_olcum_ve_bes_yol(self):
        for p in HEPSI:
            bm = load_benchmark(p)
            self.assertEqual(bm.provenance, "measured", p.name)
            self.assertEqual(len(bm.yollar), 5, p.name)
            self.assertEqual(bm.protocol.get("iters"), 300, p.name)

    def test_aritmetik_ve_makulluk(self):
        for p in HEPSI:
            bm = load_benchmark(p)
            self.assertEqual(check_arithmetic(bm), [], p.name)
            self.assertEqual(check_plausibility(bm, MAX_3090), [], p.name)

    def test_varsayilan_esik_3090_icin_uyarir(self):
        # fp16_fp16acc ~133 TF: 100 TF varsayilan esik bunu yakalar, bu yuzden --max-tflops gerekir.
        self.assertNotEqual(check_plausibility(load_benchmark(STOK)), [])

    def test_ayirt_edici(self):
        cmp = compare(load_benchmark(STOK), [load_benchmark(p) for p in UNLOCKS])
        self.assertTrue(discriminates(cmp))

    def test_ikikart_3090_ayirt_edici(self):
        cmp = compare(load_benchmark(STOK), [load_benchmark(IKIKART_3090)])
        self.assertTrue(discriminates(cmp))

    def test_ikikart_3060_ayirt_edici(self):
        cmp = compare(load_benchmark(STOK_3060), [load_benchmark(IKIKART_3060)])
        self.assertTrue(discriminates(cmp))

    def test_ikikart_dogru_kart_olculdu(self):
        """Iki kartli sistemde telemetri olculen kartin kendisinden gelmeli."""
        for p, ad, genislik in ((IKIKART_3090, "RTX 3090", "16"), (IKIKART_3060, "RTX 3060", "4")):
            env = json.loads(p.read_text(encoding="utf-8"))["environment"]
            self.assertIn(ad, env["nvidia_smi"]["gpu"]["name"], p.name)
            self.assertIn(ad, env["nvml"]["gpu_adi"], p.name)
            self.assertEqual(env["nvidia_smi"]["gpu"]["pcie.link.width.current"], genislik, p.name)
            self.assertEqual(env["cuda_device_sayisi"], 1, p.name)

    def test_kisisel_veri_temizlenmis(self):
        for p in HEPSI:
            ham = p.read_text(encoding="utf-8")
            for yasak in ("hostname", "Users", "AppData"):
                self.assertNotIn(yasak, ham, f"{p.name}: {yasak} kalmis")
            veri = json.loads(ham)
            for dll in veri["environment"]["dlls"].values():
                self.assertNotIn("\\", dll, p.name)
                self.assertNotIn("/", dll, p.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
