# Karşılaştırma sonucunu Markdown raporuna çevirir; her sayı kanıt dosyasına dayanır.
"""Markdown report rendering."""

from __future__ import annotations

from typing import List

from .compare import Comparison, control_verdict, discriminates, environment_mismatches, same_boot


def _f(v, nd: int = 2, suffix: str = "") -> str:
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}{suffix}"


def render_markdown(cmp: Comparison, baslik: str = "GPU Benchmark QA Report") -> str:
    """Karşılaştırmayı Markdown olarak üretir."""
    satir: List[str] = []
    satir.append(f"# {baslik}")
    satir.append("")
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
    basliklar = ["Yol", "Rol", "Stok TF"]
    for u in cmp.unlock:
        basliklar.append(f"{u.label} TF")
    basliklar.append("Oran")
    satir.append("| " + " | ".join(basliklar) + " |")
    satir.append("|" + "|".join(["---"] * len(basliklar)) + "|")
    for ad, p in cmp.yollar.items():
        hucre = [ad, p.rol or "-", _f(p.stok_tflops)]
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
    env = environment_mismatches(cmp)
    uyari.extend(env)
    sb = same_boot(cmp)
    if sb is False:
        uyari.append("stok ve unlock farkli boot/tarihte - ayni boot kiyasi degil")
    elif sb is None:
        uyari.append("ayni boot olup olmadigi belirlenemedi (tarih alani eksik)")
    if not uyari:
        satir.append("- yok")
    else:
        for u in uyari:
            satir.append(f"- {u}")
    satir.append("")
    return "\n".join(satir)
