"""Testkorpus-Generator fuer den Scanner.

Erzeugt Cover-Bilder, bettet Payloads mit variierenden Masken/Orders ein und
schreibt eine manifest.json mit der bekannten Antwort (ground truth). Zusaetzlich
5 Negativkontrollen ohne Payload.

Deterministisch (feste Seeds), damit Laeufe reproduzierbar sind.
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

import stegcommon as sc
from stegembed import embed, verify, load_rgb

OUTDIR = os.path.join(os.path.dirname(__file__), "corpus")


def cover_gradient(h, w, seed):
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 255, h)[:, None]
    xx = np.linspace(0, 255, w)[None, :]
    r = (yy + xx) / 2
    g = np.broadcast_to(xx, (h, w))
    b = np.broadcast_to(yy, (h, w))
    arr = np.stack([r, g, b], axis=2)
    arr += rng.normal(0, 6, arr.shape)  # leichtes Rauschen, natuerlicher
    return np.clip(arr, 0, 255).astype(np.uint8)


def cover_noise(h, w, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def cover_blobs(h, w, seed):
    """Weiche Farbflaechen, aehnlich einer Foto-Vorschau."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(max(2, h // 32), max(2, w // 32), 3), dtype=np.uint8)
    img = Image.fromarray(small, "RGB").resize((w, h), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.int16)
    arr += rng.normal(0, 4, arr.shape).astype(np.int16)
    return np.clip(arr, 0, 255).astype(np.uint8)


COVER_FUNCS = [cover_gradient, cover_noise, cover_blobs]


def make_payloads():
    url = b"https://example.com/secret?token=abcdef0123456789&id=42"  # ~56 B
    # 30-Byte ASCII-URL
    url30 = b"http://a.io/" + b"x" * 18  # genau 30
    assert len(url30) == 30
    # 400-Byte Text (druckbar)
    txt400 = (b"The quick brown fox jumps over the lazy dog. " * 10)[:400]
    assert len(txt400) == 400
    # 4KB Text
    txt4k = (b"flag{multi_bitplane_lsb_channels} " * 200)[:4096]
    assert len(txt4k) == 4096

    # ZIP-artige Payloads (Magic PK\x03\x04)
    rng = np.random.default_rng(1000)
    zip30 = b"PK\x03\x04" + bytes(rng.integers(0, 256, 26, dtype=np.uint8))
    zip400 = b"PK\x03\x04" + bytes(rng.integers(0, 256, 396, dtype=np.uint8))

    # Zufallsbytes: vom Encoder unterstuetzt (in Phase 1 verifiziert), aber als
    # headerlose Payload fuer JEDEN inhaltsbasierten Scanner unerreichbar - kein
    # Magic, keine Druckbarkeit, keine Entropie-Signatur. Daher KEIN Muss-Fund-
    # Ziel. Bleibt hier zu Doku-Zwecken definiert.
    rand400 = bytes(np.random.default_rng(2000).integers(0, 256, 400, dtype=np.uint8))

    # gzip-Blob: realistische Binaer-Payload (nicht Text), aber mit Magic
    # \x1f\x8b\x08 bei Byte 0 -> detektierbar. mtime=0 fuer Determinismus.
    import gzip as _gz
    gzip400 = _gz.compress(b"secret cargo manifest v2 - " * 40, mtime=0)

    return {
        "url30": url30,
        "url56": url,
        "txt400": txt400,
        "txt4k": txt4k,
        "zip30": zip30,
        "zip400": zip400,
        "rand400": rand400,
        "gzip400": gzip400,
    }


# 20 Positiv-Konfigurationen: variieren Maske, Kanalorder, Bitorder, Pixelorder,
# Cover-Typ, Bildgroesse und Payload.
POSITIVE = [
    # (name, cover_fn_idx, (h,w), seed, bits, order, bitorder, pixelorder, payload_key)
    ("p01", 0, (256, 256), 11, "R0,G1,B0", "RGB", "msb", "row", "url30"),
    ("p02", 1, (256, 256), 12, "R1,G1,B1", "RGB", "msb", "row", "txt400"),
    ("p03", 2, (320, 240), 13, "R0,G0,B0", "BGR", "lsb", "row", "zip30"),
    ("p04", 0, (256, 256), 14, "R2,G0,B1", "GRB", "msb", "col", "url56"),
    ("p05", 1, (200, 200), 15, "R0,G1,B2", "RGB", "lsb", "row", "zip400"),
    ("p06", 2, (300, 300), 16, "R7,G7,B7", "RGB", "msb", "row", "url30"),
    ("p07", 0, (256, 256), 17, "R0,G2,B0", "RBG", "msb", "col", "txt400"),
    ("p08", 1, (128, 128), 18, "R1,G0,B1", "RGB", "lsb", "col", "url30"),
    ("p09", 2, (256, 256), 19, "R0,G1,B0", "GBR", "msb", "row", "txt4k"),
    ("p10", 0, (256, 256), 20, "R3,G3,B3", "RGB", "lsb", "row", "url56"),
    ("p11", 1, (256, 256), 21, "R0,G0,B1", "BRG", "msb", "row", "zip30"),
    ("p12", 2, (240, 320), 22, "R2,G1,B0", "RGB", "msb", "col", "url56"),
    ("p13", 0, (256, 256), 23, "R0,G1,B0", "RGB", "lsb", "row", "gzip400"),
    ("p14", 1, (256, 256), 24, "R4,G0,B0", "RGB", "msb", "row", "url30"),
    ("p15", 2, (256, 256), 25, "R0,G5,B0", "GRB", "msb", "col", "txt400"),
    ("p16", 0, (192, 256), 26, "R1,G2,B3", "RGB", "lsb", "row", "url56"),
    ("p17", 1, (256, 256), 27, "R0,G0,B0", "RGB", "msb", "row", "txt4k"),
    ("p18", 2, (256, 256), 28, "R6,G6,B6", "BGR", "lsb", "col", "url30"),
    ("p19", 0, (256, 256), 29, "R0,G1,B2", "RBG", "msb", "row", "zip400"),
    ("p20", 1, (256, 256), 30, "R2,G2,B2", "RGB", "lsb", "row", "url56"),
]

NEGATIVE = [
    ("n01", 0, (256, 256), 101),
    ("n02", 1, (256, 256), 102),
    ("n03", 2, (300, 300), 103),
    ("n04", 0, (256, 256), 104),
    ("n05", 1, (200, 200), 105),
]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    payloads = make_payloads()
    manifest = {"positive": [], "negative": []}

    for name, fnidx, (h, w), seed, bits, order, bitorder, pixelorder, pkey in POSITIVE:
        cover = COVER_FUNCS[fnidx](h, w, seed)
        plane_of = sc.parse_bits(bits)
        data = payloads[pkey]
        out, positions = embed(cover, data, plane_of, order, bitorder, pixelorder)
        path = os.path.join(OUTDIR, f"{name}.png")
        Image.fromarray(out, "RGB").save(path)
        reloaded = load_rgb(path)
        assert np.array_equal(reloaded, out), f"{name}: Roundtrip verlustbehaftet"
        verify(cover, reloaded, positions)
        manifest["positive"].append(
            {
                "name": name,
                "file": os.path.basename(path),
                "size": [h, w],
                "bits": bits,
                "order": order,
                "bitorder": bitorder,
                "pixelorder": pixelorder,
                "payload_type": pkey,
                "payload_len": len(data),
            }
        )
        print(f"  {name}: {pkey} ({len(data)}B) bits={bits} {order}/{bitorder}/{pixelorder}")

    for name, fnidx, (h, w), seed in NEGATIVE:
        cover = COVER_FUNCS[fnidx](h, w, seed)
        path = os.path.join(OUTDIR, f"{name}.png")
        Image.fromarray(cover, "RGB").save(path)
        manifest["negative"].append(
            {"name": name, "file": os.path.basename(path), "size": [h, w]}
        )
        print(f"  {name}: NEGATIVKONTROLLE (kein Payload)")

    with open(os.path.join(OUTDIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n{len(POSITIVE)} Positiv + {len(NEGATIVE)} Negativ -> {OUTDIR}")
    print("Alle Verifikations-Assertions bestanden.")


if __name__ == "__main__":
    main()
