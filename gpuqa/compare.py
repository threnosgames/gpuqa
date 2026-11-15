# Stok ve unlock kosumlarini karsilastirir; coklu baseline, kontrol toleransi ve ortam uyarilari.
"""Comparison of stock vs unlocked benchmark runs."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Optional, Sequence, Union

from .model import Benchmark, PathResult

# Kontrol yolunun "duz kaldi" sayilmasi icin izin verilen en buyuk sapma.
DEFAULT_CONTROL_TOLERANCE = 0.10

# Bu degerin disinda kalan provenance gercek olcum sayilmaz.
MEASURED_PROVENANCE = "measured"


@dataclass
class PathComparison:
    """Tek bir yolun stok vs unlock karsilastirmasi."""

    ad: str
    rol: str
    stok_tflops: float
    unlock_tflops: List[Optional[float]]
    # Coklu stok baseline destegi: tum stok degerleri (ilk eleman stok_tflops ile ayni).
    stok_tflops_hepsi: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.stok_tflops_hepsi:
            self.stok_tflops_hepsi = [self.stok_tflops]

    @property
    def oranlar(self) -> List[float]:
        """Her (unlock, stok) cifti icin oran - coklu baseline'da tam capraz."""
        return [
            u / s
            for u in self.unlock_tflops
            for s in self.stok_tflops_hepsi
            if u is not None and s
        ]

    @property
    def oran_min(self) -> Optional[float]:
        o = self.oranlar
        return min(o) if o else None

    @property
    def oran_max(self) -> Optional[float]:
        o = self.oranlar
        return max(o) if o else None

    @property
    def stok_min(self) -> Optional[float]:
        return min(self.stok_tflops_hepsi) if self.stok_tflops_hepsi else None

    @property
    def stok_max(self) -> Optional[float]:
        return max(self.stok_tflops_hepsi) if self.stok_tflops_hepsi else None

    @property
    def stok_median(self) -> Optional[float]:
        return statistics.median(self.stok_tflops_hepsi) if self.stok_tflops_hepsi else None

    @property
    def kontrol_mu(self) -> bool:
        return (self.rol or "").lower() == "control"


@dataclass
class Comparison:
    """Tam karsilastirma sonucu."""

    stok: Benchmark
    unlock: List[Benchmark]
    yollar: Dict[str, PathComparison] = field(default_factory=dict)
    yalniz_stok: List[str] = field(default_factory=list)
    yalniz_unlock: List[str] = field(default_factory=list)
    # Coklu stok baseline: tum stok kosumlari (ilk eleman stok ile ayni).
    stok_hepsi: List[Benchmark] = field(default_factory=list)
    # Karsilastirmada gercekten kullanilan kontrol toleransi (denetlenebilir).
    control_tolerance: float = DEFAULT_CONTROL_TOLERANCE

    def __post_init__(self) -> None:
        if not self.stok_hepsi:
            self.stok_hepsi = [self.stok]

    def tensor_yollari(self) -> List[PathComparison]:
        """Kontrol olmayan (unlock'tan etkilenmesi beklenen) yollar."""
        return [p for p in self.yollar.values() if not p.kontrol_mu]

    def kontrol_yollari(self) -> List[PathComparison]:
        return [p for p in self.yollar.values() if p.kontrol_mu]

    def coklu_stok_mu(self) -> bool:
        return len(self.stok_hepsi) > 1


def _normalize_stok(stok: Union[Benchmark, Sequence[Benchmark]]) -> List[Benchmark]:
    """Tek Benchmark veya liste kabul edip listeye cevirir."""
    if isinstance(stok, Benchmark):
        return [stok]
    if isinstance(stok, (list, tuple)) and stok:
        for s in stok:
            if not isinstance(s, Benchmark):
                raise TypeError("stok listesi yalniz Benchmark icermeli")
        return list(stok)
    raise TypeError("stok en az bir Benchmark olmali")


def _yol_degeri(r: Optional[PathResult]) -> Optional[float]:
    if r is None:
        return None
    v = r.tflops_yeniden if r.tflops_yeniden is not None else r.tflops_iddia
    if v is None or v <= 0:
        return None
    return v


def compare(
    stok: Union[Benchmark, Sequence[Benchmark]],
    unlock: List[Benchmark],
    control_tolerance: float = DEFAULT_CONTROL_TOLERANCE,
) -> Comparison:
    """Stok kosum(lar)ini bir veya daha fazla unlock kosumuyla karsilastirir.

    stok tek bir Benchmark ya da Benchmark listesi olabilir. Birden fazla
    stok baseline verilirse oranlar her (unlock, stok) cifti uzerinden hesaplanir
    ve raporlanan oran_min/oran_max gercek caprazi yansitir.
    """
    stok_list = _normalize_stok(stok)
    cmp = Comparison(
        stok=stok_list[0],
        unlock=list(unlock),
        stok_hepsi=stok_list,
        control_tolerance=control_tolerance,
    )

    # Tum stok kosumlarinda gorulen yollarin birlesimi (sira korunur).
    gorulen: List[str] = []
    for s in stok_list:
        for ad in s.yollar:
            if ad not in gorulen:
                gorulen.append(ad)

    for ad in gorulen:
        stok_degerleri: List[float] = []
        rol = None
        for s in stok_list:
            sr = s.yollar.get(ad)
            v = _yol_degeri(sr)
            if v is not None:
                stok_degerleri.append(v)
                if rol is None and sr is not None:
                    rol = sr.rol
        if not stok_degerleri:
            continue
        unlock_degerleri = [_yol_degeri(u.yollar.get(ad)) for u in cmp.unlock]
        if all(v is None for v in unlock_degerleri):
            cmp.yalniz_stok.append(ad)
            continue
        cmp.yollar[ad] = PathComparison(
            ad=ad,
            rol=rol,
            stok_tflops=stok_degerleri[0],
            unlock_tflops=unlock_degerleri,
            stok_tflops_hepsi=stok_degerleri,
        )

    for u in unlock:
        for ad in u.yollar:
            if ad not in gorulen:
                if ad not in cmp.yalniz_unlock:
                    cmp.yalniz_unlock.append(ad)

    return cmp


def control_verdict(
    cmp: Comparison, tolerance: Optional[float] = None
) -> Dict[str, bool]:
    """Her kontrol yolunun duz kalip kalmadigini soyler.

    tolerance verilmezse karsilastirmanin kendi control_tolerance degeri
    kullanilir - boylece bayrak gercekten etkili olur.
    """
    tol = cmp.control_tolerance if tolerance is None else tolerance
    sonuc: Dict[str, bool] = {}
    for p in cmp.kontrol_yollari():
        o_min, o_max = p.oran_min, p.oran_max
        if o_min is None or o_max is None:
            continue
        sonuc[p.ad] = abs(o_max - 1.0) <= tol and abs(o_min - 1.0) <= tol
    return sonuc


def discriminates(cmp: Comparison, tensor_min: float = 1.3) -> bool:
    """Etki ayirt edici mi? Tensor yollari yukselmis VE kontroller duz kalmali."""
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
    """Kosumlar arasinda ortam farki var mi (surucu/VBIOS/GPU)?"""
    problems: List[str] = []
    for s, u in product(cmp.stok_hepsi, cmp.unlock):
        alanlar = (
            ("surucu", s.surucu(), u.surucu()),
            ("vbios", s.vbios(), u.vbios()),
            ("gpu", s.gpu_adi(), u.gpu_adi()),
        )
        for ad, stok_degeri, unlock_degeri in alanlar:
            if stok_degeri and unlock_degeri and stok_degeri != unlock_degeri:
                problems.append(
                    f"{ad} farki: stok {stok_degeri} vs {u.label} {unlock_degeri} "
                    f"({s.yol.name} / {u.yol.name})"
                )
    return problems


def protocol_mismatches(cmp: Comparison) -> List[str]:
    """Olcum protokolu (iters/size/warmup) uyusuyor mu?

    Farkli iterasyon sayisi termal/power throttle davranisini degistirir; bu,
    olcumler arasi oranlari dogrudan bozabilen gercek bir confound'dur.
    """
    problems: List[str] = []
    for s, u in product(cmp.stok_hepsi, cmp.unlock):
        for alan in ("size", "iters", "warmup"):
            s_v = (s.protocol or {}).get(alan)
            u_v = (u.protocol or {}).get(alan)
            if s_v is not None and u_v is not None and s_v != u_v:
                problems.append(
                    f"protokol farki ({alan}): stok {s_v} vs {u.label} {u_v} "
                    f"({s.yol.name} / {u.yol.name}) "
                    "- ayni protokol degil, oranlar tam es kosullu sayilmaz"
                )
    return problems


def same_boot(cmp: Comparison) -> Optional[bool]:
    """Tarih farkini bildirir; tarihlerin eslesmesi boot kimligini kanitlamaz."""
    if not cmp.unlock:
        return None
    tarihler = {(b.timestamp or "")[:10] for b in cmp.stok_hepsi + cmp.unlock}
    if "" in tarihler:
        return None
    return len(tarihler) == 1


def provenance_problems(cmp: Comparison) -> List[str]:
    """measured olmayan kosumlari bildirir (kanit gucunu dusurur)."""
    problems: List[str] = []
    for b in list(cmp.stok_hepsi) + list(cmp.unlock):
        p = (b.provenance or "unknown").strip().lower()
        if p != MEASURED_PROVENANCE:
            problems.append(
                f"provenance={b.provenance} ({b.label}) - bu dosya gercek olcum degil"
            )
    return problems
