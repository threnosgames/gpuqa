# gpuqa v0.2 testleri: coklu stok baseline, kontrol toleransi, protokol ve provenance.
"""Tests for gpuqa 0.2 additions (hardware-independent)."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from gpuqa.compare import (
    DEFAULT_CONTROL_TOLERANCE,
    compare,
    control_verdict,
    discriminates,
    environment_mismatches,
    protocol_mismatches,
    provenance_problems,
)
from gpuqa.model import load_benchmark
from gpuqa.report import render_markdown

KOK = Path(__file__).resolve().parent.parent
FIXTURES = KOK / "fixtures"
STOK = FIXTURES / "stock.json"
UNLOCK = FIXTURES / "unlocked.json"


def _yukle(yol):
    return load_benchmark(yol)


class TestCokluStok(unittest.TestCase):
    """Coklu stok baseline destegi."""

    def setUp(self):
        self.stok = _yukle(STOK)
        self.unlock = _yukle(UNLOCK)

    def test_tek_benchmark_hala_calisir(self):
        cmp = compare(self.stok, [self.unlock])
        self.assertFalse(cmp.coklu_stok_mu())
        self.assertEqual(len(cmp.stok_hepsi), 1)

    def test_liste_kabul_edilir(self):
        cmp = compare([self.stok, self.stok], [self.unlock])
        self.assertTrue(cmp.coklu_stok_mu())
        self.assertEqual(len(cmp.stok_hepsi), 2)

    def test_liste_capraz_oran_uretir(self):
        # Ikinci stok baseline'i JSON uzerinden %10 yavaslatilmis (dusuk TFLOPS).
        ham = json.loads(STOK.read_text(encoding="utf-8"))
        for r in ham.get("results", []):
            sur = r.get("sure_ms") or {}
            if sur.get("medyan"):
                sur["medyan"] = sur["medyan"] * 1.10
        fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(ham, fh)
        fh.close()
        ikinci = _yukle(fh.name)
        cmp = compare([self.stok, ikinci], [self.unlock])
        p = cmp.yollar["fp16_fp32acc"]
        self.assertEqual(len(p.stok_tflops_hepsi), 2)
        # Capraz oran: 2 stok x 1 unlock = 2 oran.
        self.assertEqual(len(p.oranlar), 2)
        self.assertLess(p.oran_min, p.oran_max)
        # Yavaslatilmis stok -> daha yuksek oran.
        self.assertGreater(p.oran_max, p.oran_min)

    def test_stok_min_medyan_max(self):
        cmp = compare([self.stok, self.stok], [self.unlock])
        p = cmp.yollar["fp16_fp32acc"]
        self.assertAlmostEqual(p.stok_min, p.stok_max, places=9)
        self.assertAlmostEqual(p.stok_median, p.stok_tflops, places=9)

    def test_bos_liste_reddedilir(self):
        with self.assertRaises(TypeError):
            compare([], [self.unlock])

    def test_raporda_coklu_stok_basligi(self):
        cmp = compare([self.stok, self.stok], [self.unlock])
        md = render_markdown(cmp)
        self.assertIn("coklu" if "coklu" in md else "çoklu", md.lower())
        self.assertIn("min/medyan/maks", md)

    def test_eksik_unlock_yolu_kendi_sutununda_kalir(self):
        eksik = copy.deepcopy(self.unlock)
        del eksik.yollar["fp16_fp32acc"]
        cmp = compare(self.stok, [eksik, self.unlock])
        p = cmp.yollar["fp16_fp32acc"]
        self.assertIsNone(p.unlock_tflops[0])
        self.assertEqual(len(p.oranlar), 1)
        satir = next(line for line in render_markdown(cmp).splitlines()
                     if line.startswith("| fp16_fp32acc "))
        self.assertEqual(satir.split("|")[4].strip(), "n/a")
        self.assertEqual(satir.split("|")[5].strip(), f"{p.unlock_tflops[1]:.2f}")


class TestKontrolToleransi(unittest.TestCase):
    """--control-tolerance artik gercekten etkili olmali."""

    def setUp(self):
        self.stok = _yukle(STOK)
        self.unlock = _yukle(UNLOCK)

    def test_varsayilan_tolerans_saklanir(self):
        cmp = compare(self.stok, [self.unlock])
        self.assertEqual(cmp.control_tolerance, DEFAULT_CONTROL_TOLERANCE)

    def test_tolerans_karsilastirmada_saklanir(self):
        cmp = compare(self.stok, [self.unlock], control_tolerance=0.42)
        self.assertEqual(cmp.control_tolerance, 0.42)

    def test_sifira_yakin_tolerans_kontrolu_saptirir(self):
        # Cok dar tolerans: kontrol yolu hafif sapmasi bile SAPMA sayilmali.
        cmp = compare(self.stok, [self.unlock], control_tolerance=1e-9)
        kv = control_verdict(cmp)
        self.assertTrue(kv)
        self.assertFalse(all(kv.values()))
        self.assertFalse(discriminates(cmp))

    def test_genis_tolerans_kontrolu_duz_sayar(self):
        cmp = compare(self.stok, [self.unlock], control_tolerance=10.0)
        kv = control_verdict(cmp)
        self.assertTrue(all(kv.values()))
        self.assertTrue(discriminates(cmp))

    def test_tolerans_raporda_gorunur(self):
        cmp = compare(self.stok, [self.unlock], control_tolerance=0.05)
        md = render_markdown(cmp)
        self.assertIn("0.050", md)


class TestProtokolUyusmazligi(unittest.TestCase):
    """iters/size farki uyari uretmeli - gercek bir confound."""

    def setUp(self):
        self.stok_ham = _yukle(STOK)
        self.unlock_ham = _yukle(UNLOCK)

    def _esitle(self, iters=30, size=4096):
        """Iki kosumun protokolunu bilinen bir degere sabitler."""
        s = copy.deepcopy(self.stok_ham)
        u = copy.deepcopy(self.unlock_ham)
        s.protocol = {"size": size, "iters": iters, "warmup": 5}
        u.protocol = {"size": size, "iters": iters, "warmup": 5}
        return s, u

    def test_ayni_protokol_uyari_yok(self):
        s, u = self._esitle(30, 4096)
        self.assertEqual(protocol_mismatches(compare(s, [u])), [])

    def test_fixture_gercekte_uyusmuyor(self):
        # Depodaki fixture'lar gercekten farkli iters ile geliyor (300 vs 30).
        uyarilar = protocol_mismatches(compare(self.stok_ham, [self.unlock_ham]))
        self.assertTrue(any("iters" in u for u in uyarilar), uyarilar)

    def test_iters_farki_uyari_uretir(self):
        s, u = self._esitle(30, 4096)
        u.protocol["iters"] = 300
        uyarilar = protocol_mismatches(compare(s, [u]))
        self.assertTrue(any("iters" in u for u in uyarilar), uyarilar)

    def test_size_farki_uyari_uretir(self):
        s, u = self._esitle(30, 4096)
        u.protocol["size"] = 2048
        uyarilar = protocol_mismatches(compare(s, [u]))
        self.assertTrue(any("size" in u for u in uyarilar), uyarilar)

    def test_warmup_farki_uyari_uretir(self):
        s, u = self._esitle(30, 4096)
        u.protocol["warmup"] = 50
        uyarilar = protocol_mismatches(compare(s, [u]))
        self.assertTrue(any("warmup" in u for u in uyarilar), uyarilar)

    def test_protokol_uyarisi_raporda(self):
        uyarilar = protocol_mismatches(compare(self.stok_ham, [self.unlock_ham]))
        self.assertTrue(uyarilar)
        md = render_markdown(compare(self.stok_ham, [self.unlock_ham]))
        self.assertIn("protokol farki", md)

    def test_ikinci_stok_protokol_farki_bildirilir(self):
        s, u = self._esitle()
        ikinci = copy.deepcopy(s)
        ikinci.protocol["iters"] = 300
        uyarilar = protocol_mismatches(compare([s, ikinci], [u]))
        self.assertEqual(len(uyarilar), 1)
        self.assertIn("stok 300 vs", uyarilar[0])

    def test_ikinci_stok_surucu_farki_bildirilir(self):
        s, u = self._esitle()
        ikinci = copy.deepcopy(s)
        ikinci.environment["nvidia_smi"]["gpu"]["driver_version"] = "0.0"
        uyarilar = environment_mismatches(compare([s, ikinci], [u]))
        self.assertEqual(len(uyarilar), 1)
        self.assertIn("stok 0.0 vs", uyarilar[0])


class TestProvenance(unittest.TestCase):
    """provenance=measured disi veri bildirilmeli ve reddedilmeli."""

    def setUp(self):
        self.stok = _yukle(STOK)
        self.unlock = _yukle(UNLOCK)

    def test_measured_temiz(self):
        cmp = compare(self.stok, [self.unlock])
        self.assertEqual(provenance_problems(cmp), [])

    def test_simulated_bildirilir(self):
        sahte = copy.deepcopy(self.stok)
        sahte.provenance = "simulated"
        cmp = compare(sahte, [self.unlock])
        sorunlar = provenance_problems(cmp)
        self.assertTrue(any("simulated" in s for s in sorunlar), sorunlar)

    def test_fixture_bildirilir(self):
        sahte = copy.deepcopy(self.stok)
        sahte.provenance = "fixture"
        cmp = compare(sahte, [self.unlock])
        self.assertTrue(any("fixture" in s for s in provenance_problems(cmp)))

    def test_provenance_uyarisi_raporda(self):
        sahte = copy.deepcopy(self.stok)
        sahte.provenance = "simulated"
        md = render_markdown(compare(sahte, [self.unlock]))
        self.assertIn("gercek olcum degil", md)


class TestCliDavranis(unittest.TestCase):
    """CLI seviyesinde provenance kapisi ve coklu stok."""

    def _yaz(self, veri):
        fh = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        )
        json.dump(veri, fh)
        fh.close()
        return fh.name

    def test_strict_provenance_hata_verir(self):
        from gpuqa.cli import main

        ham = json.loads(STOK.read_text(encoding="utf-8"))
        ham["provenance"] = "simulated"
        yol = self._yaz(ham)
        self.assertEqual(main(["validate", yol]), 0)
        self.assertEqual(main(["validate", yol, "--strict"]), 1)

    def test_compare_measured_olmayani_reddeder(self):
        from gpuqa.cli import main

        ham = json.loads(STOK.read_text(encoding="utf-8"))
        ham["provenance"] = "simulated"
        yol = self._yaz(ham)
        self.assertEqual(main(["compare", "--stok", yol, "--unlock", str(UNLOCK)]), 1)
        self.assertEqual(
            main(["compare", "--stok", yol, "--unlock", str(UNLOCK),
                  "--allow-non-measured"]),
            0,
        )

    def test_coklu_stok_cli_kabul_eder(self):
        from gpuqa.cli import main

        self.assertEqual(
            main(["compare", "--stok", str(STOK), "--stok", str(STOK),
                  "--unlock", str(UNLOCK)]),
            0,
        )

    def test_json_kontrol_hukmu_toleransi_kullanir(self):
        from gpuqa.cli import main

        with tempfile.TemporaryDirectory() as dizin:
            yol = Path(dizin) / "report.json"
            self.assertEqual(main([
                "compare", "--stok", str(STOK), "--unlock", str(UNLOCK),
                "--control-tolerance", "0", "--json-out", str(yol),
            ]), 0)
            yollar = json.loads(yol.read_text(encoding="utf-8"))["yollar"]
            self.assertIs(yollar["fp16_fp16acc"]["kontrol_duz"], False)
            self.assertIsNone(yollar["fp16_fp32acc"]["kontrol_duz"])


if __name__ == "__main__":
    unittest.main()