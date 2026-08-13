"""Gemeinsames Bit-Layout fuer Encoder (stegembed) und Scanner (stegscan).

Dieses Modul ist der VERTRAG. Encoder und Scanner muessen exakt dieselbe
Abbildung von Payload-Bits auf Pixel/Kanal/Bitplane verwenden, sonst findet
der Scanner nichts.

Layout-Modell
-------------
Pro Pixel werden die drei Kanaele in einer festgelegten Reihenfolge besucht
(channel order). Jeder Kanal liefert genau ein Bit, gelesen/geschrieben aus
seiner zugewiesenen Bitplane (plane_of[channel]). Ergibt 3 Payload-Bits pro
Pixel. Die Pixel werden in Pixel-Order (row- oder column-major) durchlaufen.

Suchraum des Scanners:
  Bitplane pro Kanal   0..7 unabhaengig je R/G/B   -> 8*8*8 = 512
  Kanalreihenfolge     RGB RBG GRB GBR BRG BGR     -> 6
  Bit-Order            msb-first, lsb-first         -> 2
  Pixel-Order          row-major, column-major      -> 2
  Gesamt: 12288 Varianten
"""

from __future__ import annotations

import itertools
import re

import numpy as np

CHAN_IDX = {"R": 0, "G": 1, "B": 2}
IDX_CHAN = {0: "R", 1: "G", 2: "B"}

CHANNEL_ORDERS = ["RGB", "RBG", "GRB", "GBR", "BRG", "BGR"]
BIT_ORDERS = ["msb", "lsb"]
PIXEL_ORDERS = ["row", "col"]


def parse_bits(spec: str) -> dict[int, int]:
    """'R0,G1,B0' -> {0:0, 1:1, 2:0} (Kanalindex -> Bitplane)."""
    mapping: dict[int, int] = {}
    for tok in spec.split(","):
        tok = tok.strip()
        m = re.fullmatch(r"([RGB])([0-7])", tok, re.IGNORECASE)
        if not m:
            raise ValueError(f"ungueltige Bit-Spec '{tok}', erwartet z.B. R0,G1,B0")
        c = CHAN_IDX[m.group(1).upper()]
        if c in mapping:
            raise ValueError(f"Kanal {IDX_CHAN[c]} doppelt in Bit-Spec")
        mapping[c] = int(m.group(2))
    if set(mapping) != {0, 1, 2}:
        raise ValueError("Bit-Spec muss genau R, G und B abdecken")
    return mapping


def bits_to_str(plane_of: dict[int, int]) -> str:
    return ",".join(f"{IDX_CHAN[c]}{plane_of[c]}" for c in (0, 1, 2))


def pixel_sequence(h: int, w: int, pixel_order: str) -> np.ndarray:
    """Liefert (N,2)-Array von (row, col) in der gewuenschten Reihenfolge."""
    if pixel_order == "row":
        rr, cc = np.divmod(np.arange(h * w), w)
    elif pixel_order == "col":
        cc, rr = np.divmod(np.arange(h * w), h)
    else:
        raise ValueError(f"unbekannte pixel_order '{pixel_order}'")
    return np.stack([rr, cc], axis=1)


def payload_to_bits(data: bytes, bit_order: str) -> np.ndarray:
    """Bytes -> flaches uint8-Array aus 0/1."""
    arr = np.frombuffer(data, dtype=np.uint8)
    # bits[i] = MSB-first Zerlegung
    bits = np.unpackbits(arr)  # msb-first je Byte
    if bit_order == "lsb":
        bits = bits.reshape(-1, 8)[:, ::-1].reshape(-1)
    elif bit_order != "msb":
        raise ValueError(f"unbekannte bit_order '{bit_order}'")
    return bits.astype(np.uint8)


def bits_to_payload(bits: np.ndarray, bit_order: str) -> bytes:
    """Umkehrung von payload_to_bits (auf ein Vielfaches von 8 gekuerzt)."""
    n = (len(bits) // 8) * 8
    bits = np.asarray(bits[:n], dtype=np.uint8).reshape(-1, 8)
    if bit_order == "lsb":
        bits = bits[:, ::-1]
    elif bit_order != "msb":
        raise ValueError(f"unbekannte bit_order '{bit_order}'")
    return np.packbits(bits.reshape(-1)).tobytes()


def bit_stream_positions(
    h: int, w: int, plane_of: dict[int, int], channel_order: str, pixel_order: str, n_bits: int
):
    """Positionen der ersten n_bits Payload-Bits.

    Rueckgabe: (rows, cols, chans, planes) je Laenge n_bits, in Payload-Reihenfolge.
    """
    chan_seq = [CHAN_IDX[c] for c in channel_order]  # z.B. [0,1,2]
    n_pixels = (n_bits + 2) // 3
    pix = pixel_sequence(h, w, pixel_order)[:n_pixels]  # (n_pixels, 2)

    rows = np.repeat(pix[:, 0], 3)[:n_bits]
    cols = np.repeat(pix[:, 1], 3)[:n_bits]
    chans = np.tile(np.array(chan_seq, dtype=np.intp), n_pixels)[:n_bits]
    planes = np.array([plane_of[c] for c in chans], dtype=np.uint8)
    return rows, cols, chans, planes


def capacity_bits(h: int, w: int) -> int:
    return h * w * 3


def all_variants():
    """Iterator ueber alle 12288 (plane_of, channel_order, bit_order, pixel_order)."""
    for pr, pg, pb in itertools.product(range(8), repeat=3):
        plane_of = {0: pr, 1: pg, 2: pb}
        for co in CHANNEL_ORDERS:
            for bo in BIT_ORDERS:
                for po in PIXEL_ORDERS:
                    yield plane_of, co, bo, po
