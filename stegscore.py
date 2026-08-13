"""stegscore - Gestaffelte Bewertung (Phase 3).

Billig nach teuer, jede Stufe liefert einen Teilscore; Ausgabe sortiert nach
Gesamtscore. Kein hartes Ja/Nein - der Nutzer entscheidet.

  Stufe 1  Magic Bytes        (Dictionary-Lookup, praktisch gratis)
  Stufe 2  Shannon-Entropie   (nur gekoppelt an Druckbarkeit wertend)
  Stufe 3  Druckbarkeit       (Anteil + fuehrende Lauflaenge ab Byte 0)
  Stufe 4  Woerterbuch        (nur fuer Ueberlebende von 1-3)

Zwei Fallen, die hier bewusst vermieden werden:
  * Hohe Bitplanes glatter Cover ergeben lange 0x00/0xFF-Runs -> niedrige
    Entropie. Niedrige Entropie ALLEIN darf daher nicht punkten, sonst schlaegt
    der Scanner in jedem sauberen Bild an (Akzeptanzkriterium #2 kaputt).
  * Kurze Payloads (30 B) verschwinden im 4 KB-Fenster im Cover-Rauschen. Die
    fuehrende Druckbar-Lauflaenge ab Byte 0 faengt sie trotzdem, weil echte
    Payloads headerlos bei Byte 0 beginnen.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

import stegcommon as sc

# --- Stufe 1: Magic Bytes ---------------------------------------------------
# Bewusst >=3-4 Byte lange Signaturen, damit zufaellige 2-Byte-Treffer in
# sauberen Bildern (z.B. gzip \x1f\x8b) nicht als Fund durchgehen.
MAGICS = [
    (b"PK\x03\x04", "zip"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"%PDF-", "pdf"),
    (b"7z\xbc\xaf\x27\x1c", "7z"),
    (b"Rar!\x1a\x07", "rar"),
    (b"\x1f\x8b\x08", "gzip"),
    (b"\x7fELF", "elf"),
    (b"\xfd7zXZ\x00", "xz"),
]

# Strong tokens: praktisch nie in Zufallsbytes, starkes Text-Signal.
STRONG_TOKENS = [
    b"http://", b"https://", b"ftp://", b"www.", b"flag{", b"byte{",
    b"BEGIN", b"<?xml", b"<html", b"<!doc", b"-----",
]
ENGLISH_WORDS = [
    b" the ", b" and ", b" for ", b" you ", b" that", b" with", b" this",
    b" are ", b" was ", b" not ",
]

PRINTABLE = set(range(0x20, 0x7F)) | {0x09, 0x0A, 0x0D}

# Aus den Messungen abgeleitet (siehe test_phase3): sauberste Bilder bleiben
# klar darunter, jede echte Text/Magic-Payload klar darueber.
THRESHOLD = 15.0


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


def printable_ratio(data: bytes) -> float:
    if not data:
        return 0.0
    b = np.frombuffer(data, dtype=np.uint8)
    printable = ((b >= 0x20) & (b <= 0x7E)) | (b == 0x09) | (b == 0x0A) | (b == 0x0D)
    return float(printable.mean())


def leading_printable_run(data: bytes) -> int:
    n = 0
    for byte in data:
        if byte in PRINTABLE:
            n += 1
        else:
            break
    return n


@dataclass(order=True)
class ScoreResult:
    score: float
    # ab hier nicht in den Vergleich (order) einbeziehen
    variant: object = field(compare=False, default=None)
    magic: str | None = field(compare=False, default=None)
    entropy: float = field(compare=False, default=0.0)
    printable: float = field(compare=False, default=0.0)
    lead_run: int = field(compare=False, default=0)
    words: list = field(compare=False, default_factory=list)
    preview: str = field(compare=False, default="")
    hexprefix: str = field(compare=False, default="")


def score_prefix(prefix: bytes, variant=None) -> ScoreResult:
    """Bewertet einen Prefix. Gestaffelt: teure Stufen nur bei Ueberlebenden."""
    score = 0.0
    res = ScoreResult(score=0.0, variant=variant)

    # --- Stufe 1: Magic Bytes ---
    for sig, name in MAGICS:
        if prefix.startswith(sig):
            res.magic = name
            score += 45.0
            break
    if res.magic == "gzip" and len(prefix) > 3 and prefix[3:4] not in b"\x00\x01\x02\x03":
        pass  # gzip: 4. Byte ist Flags, keine strenge Pruefung noetig

    # --- Stufe 3: Druckbarkeit (vor Stufe 2 verrechnet, da Stufe 2 daran koppelt) ---
    head512 = prefix[:512]
    pr = printable_ratio(head512)
    lead = leading_printable_run(prefix)
    res.printable = pr
    res.lead_run = lead

    # Fuehrende Lauflaenge: faengt kurze Text-Payloads ab Byte 0.
    run_score = min(lead, 40) * 0.8  # bis 32
    # Anteil ueber 512: faengt lange, durchgehende Text-Payloads.
    ratio_score = max(0.0, (pr - 0.85) / 0.15) * 20.0  # 0 unter 0.85, bis 20
    score += run_score + ratio_score

    text_signal = (lead >= 6) or (pr > 0.85) or (res.magic is not None)

    # --- Stufe 2: Entropie (nur wertend, wenn ein Text-Signal vorliegt) ---
    H = shannon_entropy(head512)
    res.entropy = H
    if text_signal and res.magic is None and H < 6.5:
        score += (6.5 - H) / 6.5 * 10.0  # bis ~10 fuer sehr regelmaessigen Text

    # --- Stufe 4: Woerterbuch (nur fuer Ueberlebende von 1-3) ---
    if text_signal:
        # Kandidaten-Textregion: fuehrender Lauf, mindestens 64 B versuchen
        region = prefix[: max(lead, 64)]
        lower = region.lower()
        hits = []
        strong = 0
        for tok in STRONG_TOKENS:
            if tok.lower() in lower:
                strong += 1
                hits.append(tok.decode("latin1"))
        eng = 0
        for tok in ENGLISH_WORDS:
            if tok in lower:
                eng += 1
                hits.append(tok.decode("latin1").strip())
        score += min(strong, 2) * 12.0 + min(eng, 4) * 3.0
        res.words = hits

    res.score = score
    # Vorschau
    prev = bytes(b if b in PRINTABLE else 0x2E for b in prefix[:48])
    res.preview = prev.decode("latin1")
    res.hexprefix = prefix[:16].hex(" ")
    return res


def scan_image(
    arr: np.ndarray,
    top_n: int = 10,
    prefix_bytes: int = 4096,
    progress=None,
    min_entropy: float | None = None,
    collect: list | None = None,
    collect_above: float = 0.0,
):
    """Streamt alle 12288 Varianten und liefert die Top-N nach Score.

    Speichert nie alle Ergebnisse: ein Heap der Groesse top_n genuegt.

    min_entropy: verwirft Varianten mit Prefix-Entropie < min_entropy (opt-in,
                 um gezielt hoch-entropische/verschluesselte Payloads zu suchen).
    collect:     falls eine Liste uebergeben wird, werden alle Ergebnisse mit
                 score >= collect_above dort gesammelt (fuer --dump-all).
    """
    from stegextract import Extractor

    ex = Extractor(arr, prefix_bytes=prefix_bytes)
    heap: list[ScoreResult] = []
    total = ex.n_variants
    i = 0
    for v, prefix in ex.iter_prefixes():
        i += 1
        if progress and (i % 256 == 0 or i == total):
            progress(i, total)
        r = score_prefix(prefix, v)
        if min_entropy is not None and r.entropy < min_entropy:
            continue
        if collect is not None and r.score >= collect_above:
            collect.append(r)
        if len(heap) < top_n:
            heapq.heappush(heap, r)
        elif r.score > heap[0].score:
            heapq.heapreplace(heap, r)
    return sorted(heap, key=lambda r: r.score, reverse=True)
