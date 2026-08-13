# Multi-Bitplane LSB Scanner

A steganography scanner that searches a **different** bit-plane per color
channel — finding payloads that are structurally invisible to zsteg,
StegOnline, Aperisolve, and stegsolve.

## The problem

zsteg and comparable tools apply one bit index to **all color channels at
once** (`b1,rgb`, `b2,rgb`, …). Their syntax offers no way to pick a different
bit index per channel.

A payload that sits on, say, **R bit 0, G bit 1, B bit 0** simply does not exist
in their search space — not because the tools are bad, but because the
combination isn't representable there. Statistical detectors (SPA, RS analysis,
Chi², Weighted Stego) also stay quiet on small payloads.

This tool searches the **full cross product**:

| Dimension | Values | Count |
|---|---|---|
| Bit index per channel | 0–7, independent per R/G/B | 512 |
| Channel order | RGB, RBG, GRB, GBR, BRG, BGR | 6 |
| Bit order | MSB-first, LSB-first | 2 |
| Pixel order | row-major, column-major | 2 |
| **Total** | | **12,288 variants** |

## Installation

No install needed, just Python 3.10+ with two standard packages:

```
pip install numpy pillow
```

## Usage

### Scanning

```
python stegscan.py <image.png> [options]
```

| Option | Effect |
|---|---|
| `--top N` | Number of hits to show (default 10) |
| `--json` | Machine-readable output instead of a table |
| `--threshold T` | Candidate threshold (default 15.0) |
| `--min-entropy X` | Only variants with prefix entropy ≥ X (for encrypted/compressed payloads) |
| `--prefix-bytes N` | Evaluation window in bytes (default 4096) |
| `--dump-all DIR` | Fully extract every candidate above threshold |
| `--no-progress` | Suppress the progress bar |

Example:

```
$ python stegscan.py suspect.png --top 5

suspect.png  256x256  12288 variants in 0.5s

 #   SCORE  MASK      ORD BO  PX  MAGIC   PREVIEW / HEX
-------------------------------------------------------
>1    67.8  R0,G1,B0  GBR msb row         flag{multi_bitplane_lsb_channels} flag{multi_bit
 2    14.4  R7,G1,B0  GBR msb row         Bl Ci$Ql4IM"Id0H.oe.mw._g.in.ml.t.d$Ae2Ie$Pi.Bi4
...
1 candidate(s) above threshold 15.0  (marked with >)
```

A `>` marks hits above the threshold. Extract the full payload with
`--dump-all`, one `.bin` per mask.

### Embedding (to build your own test data)

```
python stegembed.py <cover.png> <payload> -o <out.png> --bits R0,G1,B0 \
       [--order RGB] [--bitorder msb] [--pixelorder row]
```

- Lossless, PNG/BMP output only (never JPEG).
- **No length header** in the image — realistic conditions for the scanner.
- After writing, the image is re-read and an assertion verifies that **only**
  the addressed bits changed.

`<payload>` is a file path; alternatively `--text "..."` for inline ASCII.

## How scoring works

Staged, cheap to expensive — each stage shrinks the candidate set:

1. **Magic bytes** — `PK\x03\x04`, `\x89PNG`, `\xff\xd8\xff`, `%PDF`, gzip, xz,
   7z, rar, ELF … Deliberately ≥3–4 byte signatures, so a random short match in
   a clean image doesn't become a hit.
2. **Shannon entropy** — scores **only when coupled to a text signal**. Low
   entropy alone counts for nothing, otherwise every smooth high bit-plane fires.
3. **Printability** — ratio over 512 bytes **plus the leading run from byte 0**.
   The leading run catches short payloads that would otherwise drown in cover
   noise across the whole window.
4. **Dictionary** — only for survivors of 1–3: strong tokens (`http://`,
   `flag{`, …) and common English words.

Each stage contributes a partial score; output is sorted by total score. No
hard yes/no — the user decides.

## Performance

Three tricks keep the 12,288 variants fast:

- **Precompute once:** bit-planes are sampled from the prefix window a single
  time; each variant then only interleaves them — no repeated gather.
- **Prefix extraction:** the first 4 KB are enough to score. Only hits are fully
  extracted.
- **Streaming:** compute → score → discard. All variants never live in RAM at
  once.

A 1920×1080 image runs through in **under 1 second**, at ~110 MB peak RAM.

## Test corpus & acceptance

`python gen_corpus.py` builds `corpus/` with 20 positive images (varying masks,
channel/bit/pixel orders, cover types, payload sizes 30 B / 400 B / 4 KB) and 5
negative controls with no payload, plus `manifest.json` with the ground truth.

```
python test_phase2.py    # extraction vs ground truth + performance
python test_phase3.py     # filtering: find positives, keep negatives clean
```

Current status:

| Criterion | Result |
|---|---|
| 20 positives, true mask in top 3 | **20/20, all rank #1** (score 36–68) |
| 5 negatives, no hit above threshold | **5/5 clean** (max 8.0 · threshold 15.0) |
| 1920×1080 under 60 s | **0.9 s** including scoring |
| Peak RAM under 2 GB | **~110 MB** |

## Limitations

- **Pure, headerless random bytes are not findable** — they are
  information-theoretically indistinguishable from a clean image's LSB plane (no
  magic, no printability, no entropy signature). This holds for any
  content-based scanner. The encoder can embed them, but as a search target they
  are out of reach. Compressed/encrypted payloads *with* a magic header (gzip,
  zip, …) are found.

Not in v1 (flags prepared):

- Alpha channel (`--alpha`) — 8⁴ bit combinations
- Palette PNGs (`--palette`) — payload in the index rather than RGB
- Offset search (payload not starting at byte 0)
- JPEG/DCT domain

## Project layout

```
stegcommon.py    Bit-layout contract (shared by encoder & scanner)
stegembed.py     Encoder with verification assertion
stegextract.py   Extraction engine (precompute, prefix, streaming)
stegscore.py     Staged scoring + scan_image()
stegscan.py      CLI
gen_corpus.py    Test corpus generator
test_phase2.py   Extraction acceptance test
test_phase3.py   Filtering acceptance test
scanner-spec.md  Original specification
```
