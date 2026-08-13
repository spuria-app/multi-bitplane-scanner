"""stegembed - Multi-Bitplane LSB Encoder.

Verlustfrei. Schreibt Payload-Bits auf pro Kanal unterschiedliche Bitplanes.
KEIN Laengen-Header im Bild (der Scanner soll realistische Bedingungen sehen).
Nach dem Schreiben wird das Bild neu eingelesen und per Assertion geprueft,
dass sich ausschliesslich die adressierten Bits geaendert haben.

Aufruf:
  stegembed <input.png> <payload> -o <out.png> --bits R0,G1,B0
            [--order rgb] [--bitorder msb] [--pixelorder row]

<payload> ist ein Dateipfad; alternativ --text "..." fuer inline-ASCII.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

import stegcommon as sc


def load_rgb(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8).copy()


def embed(
    arr: np.ndarray,
    data: bytes,
    plane_of: dict[int, int],
    channel_order: str,
    bit_order: str,
    pixel_order: str,
) -> tuple[np.ndarray, tuple]:
    h, w = arr.shape[:2]
    bits = sc.payload_to_bits(data, bit_order)
    n_bits = len(bits)
    if n_bits > sc.capacity_bits(h, w):
        raise ValueError(
            f"Payload zu gross: {n_bits} Bits, Kapazitaet {sc.capacity_bits(h, w)} Bits"
        )

    rows, cols, chans, planes = sc.bit_stream_positions(
        h, w, plane_of, channel_order, pixel_order, n_bits
    )

    out = arr.copy()
    cur = out[rows, cols, chans]
    masked = cur & np.uint8(~(np.uint8(1) << planes) & 0xFF)
    out[rows, cols, chans] = masked | (bits << planes).astype(np.uint8)
    return out, (rows, cols, chans, planes)


def verify(original: np.ndarray, reloaded: np.ndarray, positions: tuple) -> None:
    """Assert: reloaded weicht von original NUR an adressierten Bits ab."""
    rows, cols, chans, planes = positions
    diff = original.astype(np.uint16) ^ reloaded.astype(np.uint16)

    # Maske aller erlaubten Bit-Aenderungen aufbauen
    allowed = np.zeros_like(original, dtype=np.uint8)
    np.bitwise_or.at(allowed, (rows, cols, chans), (np.uint8(1) << planes))

    illegal = diff & ~allowed.astype(np.uint16)
    n_illegal = int(np.count_nonzero(illegal))
    assert n_illegal == 0, (
        f"VERIFIKATION FEHLGESCHLAGEN: {n_illegal} Bits ausserhalb der "
        f"adressierten Positionen geaendert"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stegembed", description="Multi-Bitplane LSB Encoder")
    ap.add_argument("input", help="Cover-Bild (PNG/BMP)")
    ap.add_argument("payload", nargs="?", help="Payload-Datei")
    ap.add_argument("--text", help="Payload als ASCII-Text statt Datei")
    ap.add_argument("-o", "--out", required=True, help="Ausgabebild (.png/.bmp)")
    ap.add_argument("--bits", required=True, help="Bitplane pro Kanal, z.B. R0,G1,B0")
    ap.add_argument("--order", default="RGB", help="Kanalreihenfolge (default RGB)")
    ap.add_argument("--bitorder", default="msb", choices=sc.BIT_ORDERS)
    ap.add_argument("--pixelorder", default="row", choices=sc.PIXEL_ORDERS)
    args = ap.parse_args(argv)

    ext = os.path.splitext(args.out)[1].lower()
    if ext not in (".png", ".bmp"):
        ap.error("Ausgabe muss .png oder .bmp sein (verlustfrei), niemals JPEG")

    order = args.order.upper()
    if order not in sc.CHANNEL_ORDERS:
        ap.error(f"--order muss eine Permutation von RGB sein, nicht '{args.order}'")

    plane_of = sc.parse_bits(args.bits)

    if args.text is not None:
        data = args.text.encode("utf-8")
    elif args.payload:
        with open(args.payload, "rb") as f:
            data = f.read()
    else:
        ap.error("Payload-Datei oder --text erforderlich")

    original = load_rgb(args.input)
    out, positions = embed(original, data, plane_of, order, args.bitorder, args.pixelorder)

    Image.fromarray(out, "RGB").save(args.out)

    # Neu einlesen und verifizieren
    reloaded = load_rgb(args.out)
    assert np.array_equal(reloaded, out), "verlustbehaftetes Speichern erkannt (Roundtrip != Puffer)"
    verify(original, reloaded, positions)

    print(
        f"OK  {args.out}  {len(data)} Bytes  bits={sc.bits_to_str(plane_of)} "
        f"order={order} bitorder={args.bitorder} pixelorder={args.pixelorder}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
