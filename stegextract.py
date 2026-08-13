"""stegextract - Extraktions-Engine (Phase 2).

Durchsucht das vollstaendige Kreuzprodukt aus 12288 Varianten. Kernideen:

1. VORBERECHNUNG: Die Bitplanes werden genau einmal aus dem Prefix-Fenster
   gesampelt (48 kleine Vektoren: 3 Kanaele x 8 Bits x 2 Pixel-Orders). Pro
   Variante wird danach nur noch gestackt/interleaved - keine erneute Gather-
   Operation auf dem Vollbild.

2. PRAEFIX-EXTRAKTION: Zur Bewertung reichen die ersten 4 KB. Nur bei Treffern
   wird per extract_full() voll extrahiert. Groesster einzelner Speedup.

3. STREAMING: iter_prefixes() ist ein Generator - berechnen, ausgeben, ver-
   werfen. Es liegen nie alle 12288 Ergebnisse gleichzeitig im RAM.

Dieses Modul bewertet NICHT (das ist Phase 3). Es liefert reine Bytes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

import stegcommon as sc

PREFIX_BYTES = 4096
PREFIX_BITS = PREFIX_BYTES * 8  # 32768


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8).copy()


@dataclass
class Variant:
    plane_of: dict
    order: str
    bitorder: str
    pixelorder: str

    @property
    def bits_str(self) -> str:
        return sc.bits_to_str(self.plane_of)

    def as_dict(self) -> dict:
        return {
            "bits": self.bits_str,
            "order": self.order,
            "bitorder": self.bitorder,
            "pixelorder": self.pixelorder,
        }


class Extractor:
    """Haelt die einmalig vorberechneten Prefix-Bitplanes eines Bildes."""

    def __init__(self, arr: np.ndarray, prefix_bytes: int = PREFIX_BYTES):
        assert arr.ndim == 3 and arr.shape[2] == 3, "erwarte HxWx3 uint8"
        self.arr = arr
        self.h, self.w = arr.shape[:2]
        self.prefix_bits = min(prefix_bytes * 8, sc.capacity_bits(self.h, self.w))

        # Anzahl Pixel, die das Prefix-Fenster abdeckt (3 Bits pro Pixel)
        self.n_pixels = {}
        # planes[(c, b, po)] = uint8-Vektor der Laenge n_pixels[po]
        self.planes: dict = {}
        for po in sc.PIXEL_ORDERS:
            need_pixels = min((self.prefix_bits + 2) // 3, self.h * self.w)
            self.n_pixels[po] = need_pixels
            seq = sc.pixel_sequence(self.h, self.w, po)[:need_pixels]
            rows, cols = seq[:, 0], seq[:, 1]
            for c in range(3):
                col_vals = arr[rows, cols, c]  # einmaliger Gather pro (Kanal, Order)
                for b in range(8):
                    self.planes[(c, b, po)] = ((col_vals >> b) & 1).astype(np.uint8)

    def extract_prefix(self, v: Variant) -> bytes:
        """Prefix-Bytes fuer eine Variante - nur Stacking, kein Gather."""
        po = v.pixelorder
        p = self.n_pixels[po]
        interleaved = np.empty(3 * p, dtype=np.uint8)
        for i, cletter in enumerate(v.order):
            c = sc.CHAN_IDX[cletter]
            b = v.plane_of[c]
            interleaved[i::3] = self.planes[(c, b, po)]
        bits = interleaved[: self.prefix_bits]
        return sc.bits_to_payload(bits, v.bitorder)

    def iter_prefixes(self):
        """Generator ueber alle 12288 (Variant, prefix_bytes). Streaming."""
        for plane_of, order, bitorder, pixelorder in sc.all_variants():
            v = Variant(plane_of, order, bitorder, pixelorder)
            yield v, self.extract_prefix(v)

    @property
    def n_variants(self) -> int:
        return 8 * 8 * 8 * len(sc.CHANNEL_ORDERS) * len(sc.BIT_ORDERS) * len(sc.PIXEL_ORDERS)


def extract_full(arr: np.ndarray, v: Variant, nbytes: int | None = None) -> bytes:
    """Vollstaendige Extraktion fuer bestaetigte Treffer (nicht auf Prefix begrenzt)."""
    h, w = arr.shape[:2]
    cap_bits = sc.capacity_bits(h, w)
    n_bits = cap_bits if nbytes is None else min(nbytes * 8, cap_bits)
    n_bits -= n_bits % 8
    rows, cols, chans, planes = sc.bit_stream_positions(
        h, w, v.plane_of, v.order, v.pixelorder, n_bits
    )
    vals = (arr[rows, cols, chans] >> planes) & 1
    return sc.bits_to_payload(vals, v.bitorder)
