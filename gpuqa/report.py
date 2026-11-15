# Karşılaştırma sonucunu Markdown raporuna çevirir; her sayı kanıt dosyasına dayanır.
"""Markdown report rendering."""

from __future__ import annotations

from typing import List

from .compare import (
    Comparison,
    control_verdict,
    discriminates,
    environment_mismatches,
    protocol_mismatches,
    provenance_problems,
    same_boot,
)


def _f(v, nd: int = 2, suffix: str = "") -> str:
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}{suffix}"


def render_markdown(cmp: Comparison, baslik: str = "GPU Benchmark QA Report") -> str:
    """Karşılaştırmayı Markdown olarak üretir."""
    satir: List[str] = []
    satir.append(f"# {baslik}")
    satir.append("")
    if cmp.coklu_stok_mu():
        satir.append(f"**Stok koşum (çoklu, {len(cmp.stok_hepsi)} baseline):**")
        for s in cmp.stok_hepsi:
            satir.append(f"- {s.label} ({s.timestamp}) - dosya: {s.yol.name}")
    else:
        satir.append(f"**Stok koşum:** {cmp.stok.label} ({cmp.stok.timestamp}) - dosya: {cmp.stok.yol.name}")
    for u in cmp.unlock:
        satir.append(f"**Unlock koşum:** {u.label} ({u.timestamp}) - dosya: {u.yol.name}")
    satir.append("")
    satir.append(f"**GPU:** {cmp.stok.gpu_adi() or 'bilinmiyor'} · "
                 f"**Sürücü:** {cmp.stok.surucu() or 'bilinmiyor'} · "
                 f"**VBIOS:** {cmp.stok.vbios() or 'bilinmiyor'}")
    satir.append("")

    satir.append("## Oranlar")
    satir.append("")
    coklu = cmp.coklu_stok_mu()
    basliklar = ["Yol", "Rol", "Stok TF" if not coklu else "Stok TF (min/medyan/maks)"]
    for u in cmp.unlock:
        basliklar.append(f"{u.label} TF")
    basliklar.append("Oran")
    satir.append("| " + " | ".join(basliklar) + " |")
    satir.append("|" + "|".join(["---"] * len(basliklar)) + "|")
    for ad, p in cmp.yollar.items():
        stok_hucre = _f(p.stok_tflops)
        if coklu:
            stok_hucre = f"{_f(p.stok_min)} / {_f(p.stok_median)} / {_f(p.stok_max)}"
        hucre = [ad, p.rol or "-", stok_hucre]
        for v in p.unlock_tflops:
            hucre.append(_f(v))
        if p.oran_min is not None and p.oran_max is not None:
            if abs(p.oran_max - p.oran_min) < 1e-9:
                hucre.append(f"x{p.oran_min:.3f}")
            else:
                hucre.append(f"x{p.oran_min:.3f} - x{p.oran_max:.3f}")
        else:
            hucre.append("n/a")
        satir.append("| " + " | ".join(hucre) + " |")
    satir.append("")

    if cmp.yalniz_stok:
        satir.append(f"**Yalnız stokta olan yollar:** {', '.join(cmp.yalniz_stok)}")
    if cmp.yalniz_unlock:
        satir.append(f"**Yalnız unlock'ta olan yollar:** {', '.join(cmp.yalniz_unlock)}")
    if cmp.yalniz_stok or cmp.yalniz_unlock:
        satir.append("")

    satir.append("## Kontrol grupları")
    satir.append("")
    satir.append(f"Uygulanan kontrol toleransı: ±{cmp.control_tolerance:.3f} "
                 f"(|oran-1| bu sınırı aşarsa SAPMA sayılır)")
    satir.append("")
    kv = control_verdict(cmp)
    if not kv:
        satir.append("Kontrol yolu bulunamadi - ayirt edici kanit kurulamaz.")
    else:
        for ad, duz in kv.items():
            satir.append(f"- **{ad}**: {'DUZ (beklenen)' if duz else 'SAPMA VAR (beklenmeyen)'}")
    satir.append("")
    satir.append(f"**Ayırt edici mi:** {'EVET' if discriminates(cmp) else 'HAYIR'}")
    satir.append("")

    satir.append("## Uyaranlar")
    satir.append("")
    uyari = []
    uyari.extend(environment_mismatches(cmp))
    uyari.extend(protocol_mismatches(cmp))
    uyari.extend(provenance_problems(cmp))
    sb = same_boot(cmp)
    if sb is False:
        uyari.append("kosum tarihleri farkli - boot kimligi bilinmiyor")
    elif sb is None:
        uyari.append("ayni boot olup olmadigi belirlenemedi (tarih alani eksik)")
    else:
        uyari.append("kosum tarihleri ayni - boot kimligi bilinmiyor")
    for u in uyari:
        satir.append(f"- {u}")
    satir.append("")
    return "\n".join(satir)
