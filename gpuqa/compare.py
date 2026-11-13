# Stok ve unlock koşumlarını karşılaştırır, oranları ve kontrol grubu dengesini hesaplar.
"""Comparison of stock vs unlocked benchmark runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .model import Benchmark, PathResult

# Kontrol yolunun "düz kaldı" sayılması için izin verilen en büyük sapma.
DEFAULT_CONTROL_TOLERANCE = 0.10


@dataclass
class PathComparison:
    """Tek bir yolun stok vs unlock karşılaştırması."""

    ad: str
    rol: str
    stok_tflops: float
    unlock_tflops: List[float]

    @property
    def oranlar(self) -> List[float]:
        return [u / self.stok_tflops for u in self.unlock_tflops if self.stok_tflops]

    @property
    def oran_min(self) -> Optional[float]:
        o = self.oranlar
        return min(o) if o else None

    @property
    def oran_max(self) -> Optional[float]:
        o = self.oranlar
        return max(o) if o else None

    @property
    def kontrol_mu(self) -> bool:
        return (self.rol or "").lower() == "control"


@dataclass
class Comparison:
    """Tam karşılaştırma sonucu."""

    stok: Benchmark
    unlock: List[Benchmark]
    yollar: Dict[str, PathComparison] = field(default_factory=dict)
    yalniz_stok: List[str] = field(default_factory=list)
    yalniz_unlock: List[str] = field(default_factory=list)

    def tensor_yollari(self) -> List[PathComparison]:
        """Kontrol olmayan (unlock'tan etkilenmesi beklenen) yollar."""
        return [p for p in self.yollar.values() if not p.kontrol_mu]

    def kontrol_yollari(self) -> List[PathComparison]:
        return [p for p in self.yollar.values() if p.kontrol_mu]


def compare(
    stok: Benchmark, unlock: List[Benchmark], control_tolerance: float = DEFAULT_CONTROL_TOLERANCE
) -> Comparison:
    """Stok koşumu bir veya daha fazla unlock koşumuyla karşılaştırır."""
    cmp = Comparison(stok=stok, unlock=list(unlock))

    for ad, s in stok.yollar.items():
        deger = s.tflops_yeniden if s.tflops_yeniden is not None else s.tflops_iddia
        if deger is None or deger <= 0:
            continue
        unlock_degerleri: List[float] = []
        for u in unlock:
            ur = u.yollar.get(ad)
            if ur is None:
                continue
            uv = ur.tflops_yeniden if ur.tflops_yeniden is not None else ur.tflops_iddia
            if uv is not None and uv > 0:
                unlock_degerleri.append(uv)
        if not unlock_degerleri:
            cmp.yalniz_stok.append(ad)
            continue
        cmp.yollar[ad] = PathComparison(
            ad=ad, rol=s.rol, stok_tflops=deger, unlock_tflops=unlock_degerleri
        )

    for u in unlock:
        for ad in u.yollar:
            if ad not in stok.yollar:
                if ad not in cmp.yalniz_unlock:
                    cmp.yalniz_unlock.append(ad)

    return cmp


def control_verdict(
    cmp: Comparison, tolerance: float = DEFAULT_CONTROL_TOLERANCE
) -> Dict[str, bool]:
    """Her kontrol yolunun düz kalıp kalmadığını söyler."""
    sonuc: Dict[str, bool] = {}
    for p in cmp.kontrol_yollari():
        o_min, o_max = p.oran_min, p.oran_max
        if o_min is None or o_max is None:
            continue
        sonuc[p.ad] = abs(o_max - 1.0) <= tolerance and abs(o_min - 1.0) <= tolerance
    return sonuc


def discriminates(cmp: Comparison, tensor_min: float = 1.3) -> bool:
    """Etki ayırt edici mi? Tensor yolları yükselmiş VE kontroller düz kalmalı."""
    tensor = [p for p in cmp.tensor_yollari() if p.oran_min is not None]
    if not tensor:
        return False
    if not all(p.oran_min >= tensor_min for p in tensor):
        return False
    kontrol = control_verdict(cmp)
    if not kontrol:
        return False
    return all(kontrol.values())


def environment_mismatches(cmp: Comparison) -> List[str]:
    """Koşumlar arasında ortam farkı var mı (sürücü/VBIOS/GPU)?"""
    problems: List[str] = []
    for u in cmp.unlock:
        if cmp.stok.surucu() and u.surucu() and cmp.stok.surucu() != u.surucu():
            problems.append(
                f"surucu farki: stok {cmp.stok.surucu()} vs {u.label} {u.surucu()}"
            )
        if cmp.stok.vbios() and u.vbios() and cmp.stok.vbios() != u.vbios():
            problems.append(
                f"vbios farki: stok {cmp.stok.vbios()} vs {u.label} {u.vbios()}"
            )
        if cmp.stok.gpu_adi() and u.gpu_adi() and cmp.stok.gpu_adi() != u.gpu_adi():
            problems.append(f"gpu farki: stok {cmp.stok.gpu_adi()} vs {u.label} {u.gpu_adi()}")
    return problems


def same_boot(cmp: Comparison) -> Optional[bool]:
    """Stok ve unlock koşumları aynı boot'a mı ait? Tarih farkı varsa False."""
    if not cmp.unlock:
        return None
    stok_tarih = (cmp.stok.timestamp or "")[:10]
    unlock_tarihler = {(u.timestamp or "")[:10] for u in cmp.unlock}
    if not stok_tarih or not unlock_tarihler:
        return None
    return unlock_tarihler == {stok_tarih}
