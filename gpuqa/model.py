# Benchmark JSON'unu okur, TFLOPS'u sıfırdan hesaplar ve fiziksel olarak imkansız değerleri yakalar.
"""Data model, loading, independent recomputation and sanity checks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Bir tüketici sınıfı GPU'da bu eşiğin üstü fiziksel olarak makul değildir (RTX 3060 tepe ~51 TF).
DEFAULT_MAX_PLAUSIBLE_TFLOPS = 100.0
# JSON'daki tflops ile yeniden hesap arasında kabul edilen en büyük fark (TF).
DEFAULT_ARITHMETIC_TOLERANCE = 0.5


class BenchmarkError(Exception):
    """Benchmark dosyası okunamadı ya da şema dışı."""


@dataclass
class PathResult:
    """Tek bir GEMM yolunun ölçüm sonucu."""

    ad: str
    rol: str
    flop: Optional[float]
    sure_ms_medyan: Optional[float]
    tflops_iddia: Optional[float]
    tflops_en_iyi: Optional[float]
    nvml_clock_mhz: Optional[float]
    nvml_clock_ornek: Optional[int]
    nvml_power_w: Optional[float]
    nvml_temp_c: Optional[float]
    max_rel_hata: Optional[float]
    durum: str

    @property
    def tflops_yeniden(self) -> Optional[float]:
        """TFLOPS'u flop ve süre_ms'den bağımsız olarak hesaplar."""
        if not self.flop or not self.sure_ms_medyan:
            return None
        if self.sure_ms_medyan <= 0:
            return None
        return self.flop / (self.sure_ms_medyan / 1000.0) / 1e12

    @property
    def hesap_farki(self) -> Optional[float]:
        """Yeniden hesap ile JSON'daki değer arasındaki fark."""
        yeniden = self.tflops_yeniden
        if yeniden is None or self.tflops_iddia is None:
            return None
        return yeniden - self.tflops_iddia

    @property
    def kontrol_mu(self) -> bool:
        """Kontrol yolu mu? Unlock'tan etkilenmemesi beklenir."""
        return (self.rol or "").lower() == "control"


@dataclass
class Benchmark:
    """Tek bir benchmark koşumu."""

    yol: Path
    label: str
    timestamp: str
    provenance: str
    tool: str
    tool_version: str
    betik_sha256: Optional[str]
    protocol: Dict[str, Any]
    environment: Dict[str, Any]
    yollar: Dict[str, PathResult] = field(default_factory=dict)
    uyarilar: List[Any] = field(default_factory=list)
    ham: Dict[str, Any] = field(default_factory=dict)

    def gpu_adi(self) -> Optional[str]:
        nvml = (self.environment or {}).get("nvml") or {}
        return nvml.get("gpu_adi")

    def surucu(self) -> Optional[str]:
        smi = ((self.environment or {}).get("nvidia_smi") or {}).get("gpu") or {}
        return smi.get("driver_version")

    def vbios(self) -> Optional[str]:
        smi = ((self.environment or {}).get("nvidia_smi") or {}).get("gpu") or {}
        return smi.get("vbios_version")


def _get(d: Any, *keys: str, default: Any = None) -> Any:
    """İç içe sözlükten güvenli okuma."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_benchmark(path: str | Path) -> Benchmark:
    """Benchmark JSON dosyasını okur ve doğrular."""
    p = Path(path)
    if not p.is_file():
        raise BenchmarkError(f"dosya yok: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BenchmarkError(f"gecersiz JSON: {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise BenchmarkError(f"kok nesne sozluk degil: {p}")

    results = raw.get("results")
    if not isinstance(results, list) or not results:
        raise BenchmarkError(f"'results' dizisi yok veya bos: {p}")

    bm = Benchmark(
        yol=p,
        label=str(raw.get("label") or "unknown"),
        timestamp=str(raw.get("timestamp") or ""),
        provenance=str(raw.get("provenance") or "unknown"),
        tool=str(raw.get("tool") or "unknown"),
        tool_version=str(raw.get("tool_version") or "unknown"),
        betik_sha256=_get(raw, "provenance_detail", "betik_sha256"),
        protocol=raw.get("protocol") or {},
        environment=raw.get("environment") or {},
        uyarilar=raw.get("uyarilar") or [],
        ham=raw,
    )

    for entry in results:
        if not isinstance(entry, dict) or not entry.get("ad"):
            raise BenchmarkError(f"results icinde 'ad' alani olmayan kayit: {p}")
        ad = str(entry["ad"])
        if ad in bm.yollar:
            raise BenchmarkError(f"ayni yol adi iki kez: {ad} ({p})")
        bm.yollar[ad] = PathResult(
            ad=ad,
            rol=str(entry.get("rol") or ""),
            flop=_as_float(entry.get("flop")),
            sure_ms_medyan=_as_float(_get(entry, "sure_ms", "medyan")),
            tflops_iddia=_as_float(_get(entry, "tflops", "medyan")),
            tflops_en_iyi=_as_float(_get(entry, "tflops", "en_iyi")),
            nvml_clock_mhz=_as_float(_get(entry, "nvml", "clock_sm_mhz", "ortalama")),
            nvml_clock_ornek=_as_int(_get(entry, "nvml", "clock_sm_mhz", "ornek_sayisi")),
            nvml_power_w=_as_float(_get(entry, "nvml", "power_w", "ortalama")),
            nvml_temp_c=_as_float(_get(entry, "nvml", "temp_c", "ortalama")),
            max_rel_hata=_as_float(_get(entry, "sayisal_dogrulama", "max_rel_hata")),
            durum=str(entry.get("durum") or ""),
        )
    return bm


def _as_float(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _as_int(v: Any) -> Optional[int]:
    f = _as_float(v)
    return None if f is None else int(f)


def check_arithmetic(bm: Benchmark, tolerance: float = DEFAULT_ARITHMETIC_TOLERANCE) -> List[str]:
    """Her yol için JSON tflops'u ile bağımsız hesabı karşılaştırır."""
    problems: List[str] = []
    for ad, r in bm.yollar.items():
        fark = r.hesap_farki
        if fark is None:
            problems.append(f"{ad}: yeniden hesap yapilamadi (flop veya sure_ms eksik)")
            continue
        if abs(fark) > tolerance:
            problems.append(
                f"{ad}: aritmetik uyusmuyor - JSON {r.tflops_iddia:.2f} TF, "
                f"yeniden {r.tflops_yeniden:.2f} TF, fark {fark:+.2f} TF"
            )
    return problems


def check_plausibility(
    bm: Benchmark, max_tflops: float = DEFAULT_MAX_PLAUSIBLE_TFLOPS
) -> List[str]:
    """Fiziksel olarak imkansız TFLOPS değerlerini yakalar."""
    problems: List[str] = []
    for ad, r in bm.yollar.items():
        deger = r.tflops_yeniden if r.tflops_yeniden is not None else r.tflops_iddia
        if deger is None:
            continue
        if deger > max_tflops:
            problems.append(
                f"{ad}: {deger:.2f} TF > makul ust sinir {max_tflops:.0f} TF - "
                f"olcum gecersiz sayilmali"
            )
        if deger <= 0:
            problems.append(f"{ad}: sifir veya negatif TFLOPS ({deger})")
    return problems


def check_nvml_sampling(bm: Benchmark, min_samples: int = 10) -> List[str]:
    """NVML örnek sayısı düşükse saat/güç iddialarını zayıflatır."""
    warnings: List[str] = []
    for ad, r in bm.yollar.items():
        if r.nvml_clock_ornek is None:
            warnings.append(f"{ad}: NVML ornek sayisi yok - saat/guc iddiasi kurulamaz")
        elif r.nvml_clock_ornek < min_samples:
            warnings.append(
                f"{ad}: NVML ornek sayisi {r.nvml_clock_ornek} < {min_samples} - "
                f"saat/guc degerleri gosterge niteliginde"
            )
    return warnings
