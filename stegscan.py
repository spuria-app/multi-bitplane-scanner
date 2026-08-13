"""stegscan - CLI fuer den Multi-Bitplane LSB Scanner (Phase 4).

  stegscan <bild> [--top N] [--json] [--min-entropy X] [--dump-all <dir>]
           [--threshold T] [--prefix-bytes N] [--alpha] [--palette]

Default: Top 10 als Tabelle mit Maske, Score, Magic und Hexdump/ASCII-Prefix.
Fortschrittsbalken auf stderr (12k Varianten dauern spuerbar).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from PIL import Image
import numpy as np

import stegcommon as sc
from stegscore import scan_image, THRESHOLD
from stegextract import extract_full, Variant, load_rgb


def make_progress(enabled: bool):
    if not enabled:
        return None
    state = {"t0": time.perf_counter()}

    def cb(i, total):
        frac = i / total
        width = 30
        filled = int(width * frac)
        bar = "#" * filled + "-" * (width - filled)
        elapsed = time.perf_counter() - state["t0"]
        rate = i / elapsed if elapsed > 0 else 0
        sys.stderr.write(f"\r[{bar}] {i:5d}/{total} ({frac*100:5.1f}%) {rate:6.0f}/s")
        sys.stderr.flush()
        if i >= total:
            sys.stderr.write("\n")
            sys.stderr.flush()

    return cb


def result_to_dict(r, rank: int) -> dict:
    v = r.variant
    return {
        "rank": rank,
        "score": round(r.score, 2),
        "bits": v.bits_str,
        "order": v.order,
        "bitorder": v.bitorder,
        "pixelorder": v.pixelorder,
        "magic": r.magic,
        "entropy": round(r.entropy, 3),
        "printable": round(r.printable, 3),
        "lead_run": r.lead_run,
        "words": r.words,
        "preview": r.preview,
        "hexprefix": r.hexprefix,
    }


def print_table(results, threshold: float):
    if not results:
        print("Keine Varianten (min-entropy-Filter zu streng?).")
        return
    hdr = f"{'#':>2}  {'SCORE':>6}  {'MASKE':<9} {'ORD':<3} {'BO':<3} {'PX':<3} {'MAGIC':<6}  PREVIEW / HEX"
    print(hdr)
    print("-" * len(hdr))
    for i, r in enumerate(results, 1):
        v = r.variant
        flag = ">" if r.score >= threshold else " "
        magic = r.magic or ""
        show = r.preview if (r.printable > 0.3 or r.lead_run >= 4 or r.magic) else r.hexprefix
        print(f"{flag}{i:>1}  {r.score:6.1f}  {v.bits_str:<9} {v.order:<3} "
              f"{v.bitorder:<3} {v.pixelorder:<3} {magic:<6}  {show}")
    n_above = sum(1 for r in results if r.score >= threshold)
    print("-" * len(hdr))
    print(f"{n_above} Kandidat(en) ueber Schwelle {threshold}  (> markiert)")


def sanitize(name: str) -> str:
    return name.replace(",", "").replace(" ", "")


def dump_all(arr, candidates, outdir, threshold):
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for r in sorted(candidates, key=lambda x: x.score, reverse=True):
        v = r.variant
        data = extract_full(arr, v)
        fname = f"score{int(r.score):03d}_{sanitize(v.bits_str)}_{v.order}_{v.bitorder}_{v.pixelorder}.bin"
        with open(os.path.join(outdir, fname), "wb") as f:
            f.write(data)
        n += 1
    print(f"{n} Kandidat(en) voll extrahiert -> {outdir}", file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stegscan", description="Multi-Bitplane LSB Scanner")
    ap.add_argument("image", help="Eingabebild (PNG/BMP)")
    ap.add_argument("--top", type=int, default=10, help="Anzahl anzuzeigender Treffer (default 10)")
    ap.add_argument("--json", action="store_true", help="Maschinenlesbare JSON-Ausgabe")
    ap.add_argument("--min-entropy", type=float, default=None,
                    help="nur Varianten mit Prefix-Entropie >= X (fuer verschluesselte Payloads)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help=f"Kandidaten-Schwelle (default {THRESHOLD})")
    ap.add_argument("--prefix-bytes", type=int, default=4096, help="Bewertungsfenster in Bytes (default 4096)")
    ap.add_argument("--dump-all", metavar="DIR", help="alle Kandidaten ueber Schwelle voll extrahieren")
    ap.add_argument("--no-progress", action="store_true", help="Fortschrittsbalken unterdruecken")
    ap.add_argument("--alpha", action="store_true", help="(v2) Alpha-Kanal einbeziehen")
    ap.add_argument("--palette", action="store_true", help="(v2) Paletten-Index durchsuchen")
    args = ap.parse_args(argv)

    if args.alpha or args.palette:
        ap.error("--alpha / --palette sind fuer v2 vorgesehen und in v1 nicht implementiert")

    if not os.path.exists(args.image):
        ap.error(f"Datei nicht gefunden: {args.image}")

    arr = load_rgb(args.image)

    progress = make_progress(not args.no_progress and not args.json)
    collect = [] if args.dump_all else None

    t0 = time.perf_counter()
    top = scan_image(
        arr,
        top_n=args.top,
        prefix_bytes=args.prefix_bytes,
        progress=progress,
        min_entropy=args.min_entropy,
        collect=collect,
        collect_above=args.threshold,
    )
    dt = time.perf_counter() - t0

    if args.json:
        out = {
            "image": args.image,
            "size": list(arr.shape[:2]),
            "variants": 12288,
            "elapsed_s": round(dt, 2),
            "threshold": args.threshold,
            "results": [result_to_dict(r, i) for i, r in enumerate(top, 1)],
        }
        print(json.dumps(out, indent=2))
    else:
        h, w = arr.shape[:2]
        print(f"\n{args.image}  {w}x{h}  12288 Varianten in {dt:.1f}s\n")
        print_table(top, args.threshold)

    if args.dump_all:
        dump_all(arr, collect, args.dump_all, args.threshold)

    return 0


if __name__ == "__main__":
    sys.exit(main())
