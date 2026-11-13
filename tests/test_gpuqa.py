# gpuqa testleri: yeniden hesap, makulluk kontrolu, karsilastirma ve kontrol grubu mantigi.
"""Unit tests for gpuqa."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from gpuqa.compare import (
    compare,
    control_verdict,
    discriminates,
    environment_mismatches,
    same_boot,
)
from gpuqa.model import (
    Benchmark,
    BenchmarkError,
    PathResult,
    check_arithmetic,
    check_nvml_sampling,
    check_plausibility,
    load_benchmark,
)
from gpuqa.report import render_markdown

KOK = Path(__file__).resolve().parent.parent
FIXTURES = KOK / "fixtures"
STOK = FIXTURES / "stock.json"
UNLOCK = FIXTURES / "unlocked.json"
BOZUK = FIXTURES / "corrupt_impossible.json"


class TestYukleme(unittest.TestCase):
    def test_stok_yuklenir(self):
        bm = load_benchmark(STOK)
        self.assertEqual(bm.label, "stok-on-baseline-20261031")
        self.assertEqual(len(bm.yollar), 5)
        self.assertEqual(bm.provenance, "measured")
        self.assertEqual(bm.surucu(), "621.01")
        self.assertEqual(bm.vbios(), "94.06.25.00.87")

    def test_unlock_yuklenir(self):
        bm = load_benchmark(UNLOCK)
        self.assertEqual(bm.label, "unlock-tam")
        self.assertEqual(len(bm.yollar), 5)

    def test_dosya_yok(self):
        with self.assertRaises(BenchmarkError):
            load_benchmark(FIXTURES / "boyle-bir-dosya-yok.json")

    def test_bozuk_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bozuk.json"
            p.write_text("{ bu gecerli json degil", encoding="utf-8")
            with self.assertRaises(BenchmarkError):
                load_benchmark(p)

    def test_results_yok(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bos.json"
            p.write_text(json.dumps({"label": "x"}), encoding="utf-8")
            with self.assertRaises(BenchmarkError):
                load_benchmark(p)

    def test_ayni_yol_iki_kez(self):
        veri = {
            "label": "dup",
            "timestamp": "2026-01-01T00:00:00",
            "provenance": "fixture",
            "tool": "t",
            "tool_version": "1",
            "protocol": {"gemm": "g", "size": 4, "iters": 1, "warmup": 0, "flop_formul": "2*m*n*k"},
            "results": [
                {"ad": "fp16", "rol": "primary", "flop": 128.0,
                 "sure_ms": {"medyan": 1.0}, "tflops": {"medyan": 0.000128}},
                {"ad": "fp16", "rol": "primary", "flop": 128.0,
                 "sure_ms": {"medyan": 1.0}, "tflops": {"medyan": 0.000128}},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dup.json"
            p.write_text(json.dumps(veri), encoding="utf-8")
            with self.assertRaises(BenchmarkError):
                load_benchmark(p)


class TestYenidenHesap(unittest.TestCase):
    def test_flop_formulu(self):
        # 2 * 4096^3 = 137438953472
        self.assertEqual(2 * 4096 ** 3, 137438953472)

    def test_yeniden_hesap_formulu(self):
        r = PathResult(
            ad="test", rol="primary", flop=137438953472.0, sure_ms_medyan=3.067,
            tflops_iddia=44.81, tflops_en_iyi=None, nvml_clock_mhz=None,
            nvml_clock_ornek=None, nvml_power_w=None, nvml_temp_c=None,
            max_rel_hata=None, durum="tamam",
        )
        self.assertAlmostEqual(r.tflops_yeniden, 44.81, places=2)

    def test_stok_aritmetik_tutarli(self):
        bm = load_benchmark(STOK)
        self.assertEqual(check_arithmetic(bm), [])

    def test_unlock_aritmetik_tutarli(self):
        bm = load_benchmark(UNLOCK)
        self.assertEqual(check_arithmetic(bm), [])

    def test_tum_yollarda_fark_kucuk(self):
        for dosya in (STOK, UNLOCK):
            bm = load_benchmark(dosya)
            for ad, r in bm.yollar.items():
                self.assertIsNotNone(r.hesap_farki, f"{ad}: yeniden hesap yok")
                self.assertLess(abs(r.hesap_farki), 0.5, f"{ad}: fark cok buyuk")


class TestMakulluk(unittest.TestCase):
    def test_stok_makul(self):
        self.assertEqual(check_plausibility(load_benchmark(STOK)), [])

    def test_unlock_makul(self):
        self.assertEqual(check_plausibility(load_benchmark(UNLOCK)), [])

    def test_bozuk_fixture_yakalanir(self):
        bm = load_benchmark(BOZUK)
        sorunlar = check_plausibility(bm)
        self.assertTrue(sorunlar, "1396 TFLOPS gibi imkansiz deger yakalanmali")
        self.assertTrue(any("fp16_fp16acc" in s for s in sorunlar))

    def test_esik_ayarlanabilir(self):
        bm = load_benchmark(BOZUK)
        # Esigi cok yuksege cekersek imkansiz deger artik "makul" gorunur.
        self.assertEqual(check_plausibility(bm, max_tflops=1e9), [])

    def test_nvml_ornek_uyarisi(self):
        bm = load_benchmark(UNLOCK)
        uyarilar = check_nvml_sampling(bm, min_samples=10)
        self.assertTrue(uyarilar, "unlock kosumunda NVML ornek sayisi dusuk olmali")


class TestKarsilastirma(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cmp = compare(load_benchmark(STOK), [load_benchmark(UNLOCK)])

    def test_tum_yollar_eslesti(self):
        self.assertEqual(len(self.cmp.yollar), 5)
        self.assertEqual(self.cmp.yalniz_stok, [])
        self.assertEqual(self.cmp.yalniz_unlock, [])

    def test_tensor_oranlari(self):
        beklenen = {
            "fp16_fp32acc": 1.734,
            "bf16_fp32acc": 1.930,
            "tf32": 2.045,
        }
        for ad, oran in beklenen.items():
            p = self.cmp.yollar[ad]
            self.assertAlmostEqual(p.oran_min, oran, places=2, msg=ad)

    def test_kontrol_oranlari_duz(self):
        for ad in ("fp16_fp16acc", "fp32"):
            p = self.cmp.yollar[ad]
            self.assertLess(abs(p.oran_min - 1.0), 0.10, ad)
            self.assertLess(abs(p.oran_max - 1.0), 0.10, ad)

    def test_kontrol_hukmu(self):
        kv = control_verdict(self.cmp)
        self.assertEqual(set(kv), {"fp16_fp16acc", "fp32"})
        self.assertTrue(all(kv.values()))

    def test_ayirt_edici(self):
        self.assertTrue(discriminates(self.cmp))

    def test_ortam_uyusuyor(self):
        self.assertEqual(environment_mismatches(self.cmp), [])

    def test_ayni_boot_degil(self):
        self.assertFalse(same_boot(self.cmp))

    def test_tensor_ve_kontrol_ayrimi(self):
        self.assertEqual(len(self.cmp.tensor_yollari()), 3)
        self.assertEqual(len(self.cmp.kontrol_yollari()), 2)

    def test_kontrol_sapmasi_ayirt_ediciligi_bozar(self):
        bm = load_benchmark(STOK)
        # Kontrol yolunu yapay olarak 1.5x sisirilmis bir kopya uret.
        sahte = Benchmark(
            yol=Path("sahte.json"), label="sahte", timestamp=bm.timestamp,
            provenance="fixture", tool=bm.tool, tool_version=bm.tool_version,
            betik_sha256=None, protocol=bm.protocol, environment=bm.environment,
        )
        for ad, r in bm.yollar.items():
            carpan = 1.5 if r.kontrol_mu else 1.0
            sahte.yollar[ad] = PathResult(
                ad=ad, rol=r.rol, flop=r.flop, sure_ms_medyan=r.sure_ms_medyan,
                tflops_iddia=(r.tflops_iddia or 0) * carpan, tflops_en_iyi=None,
                nvml_clock_mhz=None, nvml_clock_ornek=None, nvml_power_w=None,
                nvml_temp_c=None, max_rel_hata=None, durum="tamam",
            )
        cmp = compare(bm, [sahte])
        self.assertFalse(discriminates(cmp), "kontrol yolu sapinca ayirt edicilik dusmeli")


class TestRapor(unittest.TestCase):
    def test_markdown_uretilir(self):
        cmp = compare(load_benchmark(STOK), [load_benchmark(UNLOCK)])
        md = render_markdown(cmp)
        self.assertIn("# GPU Benchmark QA Report", md)
        self.assertIn("fp16_fp32acc", md)
        self.assertIn("DUZ (beklenen)", md)
        self.assertIn("Ayırt edici mi:** EVET", md)

    def test_iki_unlock_kosum(self):
        cmp = compare(load_benchmark(STOK), [load_benchmark(UNLOCK), load_benchmark(UNLOCK)])
        md = render_markdown(cmp)
        self.assertIn("unlock-tam", md)


class TestSemayaUygunluk(unittest.TestCase):
    def test_sema_dosyasi_gecerli_json(self):
        sema = json.loads((KOK / "schema" / "benchmark.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(sema["type"], "object")
        self.assertIn("results", sema["required"])

    def test_fixture_zorunlu_alanlari_tasir(self):
        sema = json.loads((KOK / "schema" / "benchmark.schema.json").read_text(encoding="utf-8"))
        for dosya in (STOK, UNLOCK, BOZUK):
            veri = json.loads(dosya.read_text(encoding="utf-8"))
            for alan in sema["required"]:
                self.assertIn(alan, veri, f"{dosya.name}: {alan} eksik")

    def test_kisisel_veri_temizlenmis(self):
        """Fixture'larin hicbir metin alaninda kullanici profili yolu kalmamali."""
        def metinler(o):
            if isinstance(o, str):
                yield o
            elif isinstance(o, dict):
                for v in o.values():
                    yield from metinler(v)
            elif isinstance(o, list):
                for v in o:
                    yield from metinler(v)

        for dosya in (STOK, UNLOCK, BOZUK):
            ham = dosya.read_text(encoding="utf-8")
            self.assertNotIn("hostname", ham, f"{dosya.name}: hostname kalmis")
            veri = json.loads(ham)
            for s in metinler(veri):
                self.assertNotIn("Users", s, f"{dosya.name}: kullanici profili yolu kalmis")
                self.assertNotIn("AppData", s, f"{dosya.name}: yerel uygulama yolu kalmis")


if __name__ == "__main__":
    unittest.main(verbosity=2)
