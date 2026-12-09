# Komut satiri arayuzu: validate, recompute, compare alt komutlari.
"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .compare import compare, control_verdict
from .model import (
    DEFAULT_MAX_PLAUSIBLE_TFLOPS,
    BenchmarkError,
    check_arithmetic,
    check_nvml_sampling,
    check_plausibility,
    load_benchmark,
)
from .report import render_markdown

CIKIS_OK = 0
CIKIS_SORUN = 1


def _cmd_validate(args: argparse.Namespace) -> int:
    sorun = 0
    for yol in args.dosyalar:
        try:
            bm = load_benchmark(yol)
        except BenchmarkError as exc:
            print(f"[HATA] {yol}: {exc}")
            sorun = 1
            continue
        print(f"[OK] {Path(yol).name}  label={bm.label}  ts={bm.timestamp}  "
              f"yol={len(bm.yollar)}  provenance={bm.provenance}")
        prov = (bm.provenance or "unknown").strip().lower()
        if prov != "measured":
            print(f"   UYARI: provenance={bm.provenance} - bu dosya gercek olcum degil")
            if args.strict:
                print("   HATA: --strict verildi ve provenance 'measured' degil")
                sorun = 1
        for p in check_arithmetic(bm):
            print(f"   aritmetik: {p}")
            sorun = 1
        for p in check_plausibility(bm, args.max_tflops):
            print(f"   makulluk: {p}")
            sorun = 1
        for p in check_nvml_sampling(bm, args.min_samples):
            print(f"   nvml: {p}")
    return sorun


def _cmd_recompute(args: argparse.Namespace) -> int:
    try:
        bm = load_benchmark(args.dosya)
    except BenchmarkError as exc:
        print(f"[HATA] {exc}")
        return CIKIS_SORUN
    print(f"{'yol':<18}{'rol':<10}{'ms':>9}{'JSON TF':>10}{'yeniden TF':>12}{'fark':>9}")
    for ad, r in bm.yollar.items():
        ms = r.sure_ms_medyan if r.sure_ms_medyan is not None else float('nan')
        iddia = r.tflops_iddia if r.tflops_iddia is not None else float('nan')
        yeniden = r.tflops_yeniden if r.tflops_yeniden is not None else float('nan')
        fark = r.hesap_farki if r.hesap_farki is not None else float('nan')
        print(f"{ad:<18}{r.rol:<10}{ms:>9.3f}{iddia:>10.2f}{yeniden:>12.2f}{fark:>+9.3f}")
    return CIKIS_OK


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        stok = [load_benchmark(p) for p in args.stok]
        unlock = [load_benchmark(p) for p in args.unlock]
    except BenchmarkError as exc:
        print(f"[HATA] {exc}")
        return CIKIS_SORUN

    # provenance kapisi: measured olmayan veri karsilastirmaya giremez
    olmayan = [
        b for b in list(stok) + list(unlock)
        if (b.provenance or "unknown").strip().lower() != "measured"
    ]
    if olmayan and not args.allow_non_measured:
        adlar = ", ".join(f"{b.label}({b.provenance})" for b in olmayan)
        print(f"[HATA] measured olmayan kosum(lar): {adlar}")
        print("       Gercek olcum olmayan veri karsilastirilamaz.")
        print("       Bilerek yapiliyorsa --allow-non-measured ekleyin.")
        return CIKIS_SORUN

    cmp = compare(stok, unlock, control_tolerance=args.control_tolerance)
    print(render_markdown(cmp, baslik=args.baslik))
    if args.json_out:
        kontrol = control_verdict(cmp)
        payload = {
            "stok": [
                {"label": s.label, "timestamp": s.timestamp, "dosya": s.yol.name,
                 "provenance": s.provenance}
                for s in cmp.stok_hepsi
            ],
            "unlock": [
                {"label": u.label, "timestamp": u.timestamp, "dosya": u.yol.name,
                 "provenance": u.provenance}
                for u in unlock
            ],
            "control_tolerance": cmp.control_tolerance,
            "coklu_stok": cmp.coklu_stok_mu(),
            "yollar": {
                ad: {
                    "rol": p.rol,
                    "stok_tflops": p.stok_tflops,
                    "stok_tflops_hepsi": p.stok_tflops_hepsi,
                    "stok_min": p.stok_min,
                    "stok_median": p.stok_median,
                    "stok_max": p.stok_max,
                    "unlock_tflops": p.unlock_tflops,
                    "oran_min": p.oran_min,
                    "oran_max": p.oran_max,
                    "kontrol_duz": kontrol.get(ad),
                }
                for ad, p in cmp.yollar.items()
            },
        }
        Path(args.json_out).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nJSON yazildi: {args.json_out}")
    return CIKIS_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gpuqa",
        description="GPU GEMM benchmark kanitlarini bagimsiz dogrula ve karsilastir.",
    )
    p.add_argument("--version", action="version", version=f"gpuqa {__version__}")
    sub = p.add_subparsers(dest="komut", required=True)

    v = sub.add_parser("validate", help="JSON'u dogrula, aritmetigi ve makullugu kontrol et")
    v.add_argument("dosyalar", nargs="+")
    v.add_argument("--max-tflops", type=float, default=DEFAULT_MAX_PLAUSIBLE_TFLOPS)
    v.add_argument("--min-samples", type=int, default=10)
    v.add_argument(
        "--strict",
        action="store_true",
        help="provenance 'measured' degilse hata ver (cikis kodu 1)",
    )
    v.set_defaults(func=_cmd_validate)

    r = sub.add_parser("recompute", help="TFLOPS'u flop ve sure_ms'den yeniden hesapla")
    r.add_argument("dosya")
    r.set_defaults(func=_cmd_recompute)

    c = sub.add_parser("compare", help="stok ve unlock kosumlarini karsilastir")
    c.add_argument("--stok", required=True, action="append",
                   help="stok baseline dosyasi; birden fazla verilebilir (coklu baseline)")
    c.add_argument("--unlock", required=True, action="append")
    c.add_argument("--control-tolerance", type=float, default=0.10)
    c.add_argument("--baslik", default="GPU Benchmark QA Report")
    c.add_argument("--json-out", default=None)
    c.add_argument(
        "--allow-non-measured",
        action="store_true",
        help="provenance 'measured' olmayan veriyi dikkate al (varsayilan: reddet)",
    )
    c.set_defaults(func=_cmd_compare)

    return p


def _utf8_console() -> None:
    """Konsolu UTF-8'e ayarla; cp1254/cp857'de Turkce harfler bozulmasin."""
    for akis in (sys.stdout, sys.stderr):
        try:
            akis.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def main(argv: Optional[List[str]] = None) -> int:
    _utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BrokenPipeError:
        return CIKIS_OK
