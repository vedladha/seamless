#!/usr/bin/env python3
"""Solve a shuffled 16-piece (4x4) image puzzle with a whole-grid search.

Install:  python -m pip install Pillow numpy
Free run: python jev_puzzle_solver2.py photo.jpg --mode pixel
Jev run:  export TYPESAFE_API_KEY=...   (never paste the key into this file)
          python jev_puzzle_solver2.py photo.jpg --mode combined
Test:     python jev_puzzle_solver2.py --self-test   (offline, no API calls)

How it works (see decision_log.md for the reasons behind each step):
1. Cut the image into a rows x cols grid and shuffle it. Pieces are never rotated.
2. A free pixel scorer rates every ordered pair of tiles in both directions.
3. Jev rates only some pairs, all of them in "jev" mode, or in "combined" mode
   just each tile's top-K pixel candidates per direction. Jev sees a zoomed-in
   view of the seam. Every answer is cached on disk, so a rerun costs nothing.
4. A beam search over complete layouts picks the arrangement whose seams score
   best together. No join is locked in early, so one bad pair score cannot
   force the rest of the puzzle to go wrong.
5. Optional (--final-check): Jev looks at the top few complete layouts and
   picks the one that looks like a single coherent photo.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import itertools
import json
import math
import os
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps

# --------------------------- EDIT THESE SETTINGS ----------------------------
JEV_API_KEY = ""  # Leave blank. Set the TYPESAFE_API_KEY environment variable.
IMAGE_PATH = "input.jpg"
N_PIECES = 16
MODEL = "jev-1.14.0"
OUTPUT_DIR = "puzzle_output"
CACHE_PATH = "jev_cache.json"
# ----------------------------------------------------------------------------

API_URL = "https://api.typesafe.ai/v1/systemone"
BATCH_SIZE = 8          # Jev questions per HTTP request.
WORKERS = 4             # HTTP requests in flight at once.
SHORTLIST_K = 4         # Pixel candidates per tile and direction sent to Jev.
JEV_WEIGHT = 0.5        # Combined mode: 0 = pixels only, 1 = Jev only.
UNASKED_JEV = 0.05      # Jev score assumed for pairs Jev was not asked about.
BEAM_WIDTH = 3000
TOP_LAYOUTS = 5
RESAMPLE = Image.Resampling.LANCZOS
Pair = tuple[int, int]
Scores = dict[Pair, float]  # (a, b) -> probability that b sits right of / below a


# ------------------------------ pieces --------------------------------------
def grid_shape(n: int) -> tuple[int, int]:
    """Closest-to-square factorization (rows, columns) of n."""
    rows = math.isqrt(n)
    while n % rows:
        rows -= 1
    return rows, n // rows


def load_rgb(image: str | Path | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    with Image.open(image) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def split_image(image, n: int = N_PIECES, seed: int = 42) -> list[Image.Image]:
    """Cut into n equal tiles and shuffle them. Same cut and shuffle as v1/v2."""
    source = load_rgb(image)
    rows, cols = grid_shape(n)
    tw, th = source.width // cols, source.height // rows
    if min(tw, th) < 2:
        raise ValueError("Image is too small for the requested grid.")
    pieces = [source.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th))
              for r in range(rows) for c in range(cols)]
    random.Random(seed).shuffle(pieces)
    return pieces


DAMAGE_LEVELS = {  # level: (noise std, JPEG quality, worn edge px, blur radius)
    0: (0, None, 0, 0.0),
    1: (4, 60, 1, 0.0),
    2: (6, 30, 2, 0.0),
    3: (10, 20, 3, 0.8),
}


def damage_pieces(pieces: list[Image.Image], level: int, seed: int) -> list[Image.Image]:
    """Make tiles look like imperfect physical pieces, deterministically per seed.

    Adds sensor noise, JPEG artifacts, a few lost edge pixels (crop the border
    and stretch back) and optional blur. Same seed + level = same pixels, so
    cached Jev answers are reused on reruns.
    """
    from PIL import ImageFilter
    noise, quality, worn, blur = DAMAGE_LEVELS[level]
    if level == 0:
        return pieces
    out = []
    for k, piece in enumerate(pieces):
        rng = np.random.default_rng([seed, level, k])
        a = np.asarray(piece, dtype=np.float32) + rng.normal(0, noise, (piece.height, piece.width, 3))
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if worn:
            w, h = img.size
            img = img.crop((worn, worn, w - worn, h - worn)).resize((w, h), RESAMPLE)
        if blur:
            img = img.filter(ImageFilter.GaussianBlur(blur))
        buffer = io.BytesIO()
        img.save(buffer, "JPEG", quality=quality)
        buffer.seek(0)
        out.append(Image.open(buffer).convert("RGB"))
    return out


def evaluate_layout(layout: tuple[int, ...], seed: int, n: int = N_PIECES,
                    verbose: bool = True) -> dict:
    """Score a layout using the known shuffle (works for damaged pieces too)."""
    rows, cols = grid_shape(n)
    order = list(range(n))
    random.Random(seed).shuffle(order)  # piece k came from original cell order[k]
    where = [divmod(order[k], cols) for k in layout]
    grid = [[where[r * cols + c] == (r, c) for c in range(cols)] for r in range(rows)]
    correct = sum(map(sum, grid))
    good = total = 0
    for cell, (r0, c0) in enumerate(where):
        r, c = divmod(cell, cols)
        if c + 1 < cols:
            total += 1
            good += where[cell + 1] == (r0, c0 + 1)
        if r + 1 < rows:
            total += 1
            good += where[cell + cols] == (r0 + 1, c0)
    result = {"correct_pieces": correct, "total_pieces": n, "accuracy": 100 * correct / n,
              "perfect": correct == n, "neighbour_accuracy": 100 * good / total,
              "correct_grid": grid}
    if verbose:
        print("\nPuzzle evaluation")
        print(f"  Correct pieces: {correct}/{n} ({result['accuracy']:.1f}%)")
        print(f"  Correct neighbours: {good}/{total} ({result['neighbour_accuracy']:.1f}%)")
        print(f"  Perfect reconstruction: {result['perfect']}")
        for row in grid:
            print("   ", " ".join("OK" if ok else "XX" for ok in row))
    return result


def join_images(a: Image.Image, b: Image.Image, axis: str) -> Image.Image:
    """A is left/top, B is right/bottom."""
    w, h = a.size
    out = Image.new("RGB", (2 * w, h) if axis == "H" else (w, 2 * h))
    out.paste(a, (0, 0))
    out.paste(b, (w, 0) if axis == "H" else (0, h))
    return out


def render_layout(pieces: list[Image.Image], layout: tuple[int, ...]) -> Image.Image:
    rows, cols = grid_shape(len(pieces))
    w, h = pieces[0].size
    out = Image.new("RGB", (cols * w, rows * h))
    for cell, k in enumerate(layout):
        r, c = divmod(cell, cols)
        out.paste(pieces[k], (c * w, r * h))
    return out


# --------------------------- pixel scorer (free) ----------------------------
class PixelScorer:
    """Prediction-based seam dissimilarity, normalized per tile.

    For a candidate pair, extrapolate each tile's edge gradient one pixel
    across the seam and measure how well it predicts the other tile's edge,
    in both directions. This is much stronger than comparing the raw edge
    rows, especially on smooth gradients such as sky and snow.
    The raw dissimilarity D is turned into a 0..1 score relative to that
    tile's second-best candidate: exp(-D / second_best). That way a pair is
    trusted only when it clearly beats the alternatives.
    """

    def score(self, pieces: list[Image.Image], axis: str) -> Scores:
        arr = [np.asarray(p, dtype=np.float32) for p in pieces]
        if axis == "V":  # Treat top/bottom as left/right on transposed tiles.
            arr = [a.transpose(1, 0, 2) for a in arr]
        n = len(arr)
        D = np.full((n, n), np.inf)
        for i, j in itertools.permutations(range(n), 2):
            a, b = arr[i], arr[j]
            pred_b = 2 * a[:, -1] - a[:, -2]
            pred_a = 2 * b[:, 0] - b[:, 1]
            D[i, j] = (np.abs(pred_b - b[:, 0]).mean()
                       + np.abs(pred_a - a[:, -1]).mean())
        out = {}
        for i, j in itertools.permutations(range(n), 2):
            row = np.sort(D[i][np.isfinite(D[i])])
            col = np.sort(D[:, j][np.isfinite(D[:, j])])
            second = min(row[1] if len(row) > 1 else row[0],
                         col[1] if len(col) > 1 else col[0])
            out[i, j] = float(math.exp(-D[i, j] / (second + 1e-6)))
        return out


def shortlist(pixel: Scores, n: int, k: int) -> set[Pair]:
    """Each tile's top-k successors plus each tile's top-k predecessors."""
    keep: set[Pair] = set()
    for t in range(n):
        after = sorted((j for j in range(n) if j != t), key=lambda j: -pixel[t, j])
        before = sorted((i for i in range(n) if i != t), key=lambda i: -pixel[i, t])
        keep.update((t, j) for j in after[:k])
        keep.update((i, t) for i in before[:k])
    return keep


# ------------------------------- Jev scorer ---------------------------------
def tile_hash(img: Image.Image) -> str:
    return hashlib.sha1(img.tobytes() + repr(img.size).encode()).hexdigest()[:16]


def seam_preview(a: Image.Image, b: Image.Image, axis: str) -> Image.Image:
    """Half of each tile around the seam, enlarged so seam detail is visible."""
    w, h = a.size
    if axis == "H":
        sw = max(2, w // 2)
        a, b = a.crop((w - sw, 0, w, h)), b.crop((0, 0, sw, h))
    else:
        sh = max(2, h // 2)
        a, b = a.crop((0, h - sh, w, h)), b.crop((0, 0, w, sh))
    joined = join_images(a, b, axis)
    factor = min(1024 / max(joined.size), max(1.0, 640 / max(joined.size)))
    joined = joined.resize((max(1, round(joined.width * factor)),
                            max(1, round(joined.height * factor))), RESAMPLE)
    canvas = Image.new("RGB", (max(280, joined.width), max(280, joined.height)),
                       (127, 127, 127))
    canvas.paste(joined, ((canvas.width - joined.width) // 2,
                          (canvas.height - joined.height) // 2))
    return canvas


def fit_preview(img: Image.Image) -> Image.Image:
    img = ImageOps.contain(img, (1024, 1024), RESAMPLE)
    canvas = Image.new("RGB", (max(280, img.width), max(280, img.height)), (127, 127, 127))
    canvas.paste(img, ((canvas.width - img.width) // 2, (canvas.height - img.height) // 2))
    return canvas


def encode_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class JevClient:
    """Independent Noul (yes/no probability) questions, cached on disk."""

    def __init__(self, api_key: str, cache_path: str | Path | None = CACHE_PATH,
                 batch_size: int = BATCH_SIZE, workers: int = WORKERS):
        if not api_key.strip():
            raise ValueError("Set the TYPESAFE_API_KEY environment variable first.")
        self.api_key = api_key.strip()
        self.batch_size, self.workers = batch_size, workers
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, float] = {}
        if self.cache_path and self.cache_path.is_file():
            self.cache = json.loads(self.cache_path.read_text())
        self.lock = threading.Lock()
        self.api_calls = self.questions = self.cache_hits = self.input_tokens = 0

    def _save(self) -> None:
        if self.cache_path:
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cache, indent=0, sort_keys=True))
            tmp.replace(self.cache_path)

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        request = Request(API_URL, data=body, method="POST", headers={
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "TypeSafe-Danger-Zone-Images": "true",
        })
        for attempt in range(6):
            try:
                with urlopen(request, timeout=120) as response:
                    result = json.load(response)
                with self.lock:
                    self.api_calls += 1
                    self.input_tokens += int(result.get("usage", {}).get("input_tokens", 0))
                return result
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1200]
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 5:
                    raise RuntimeError(f"Jev HTTP {exc.code}: {detail}") from exc
                delay = min(60, 2 ** attempt)
                try:
                    delay = max(delay, float(exc.headers.get("Retry-After") or 0))
                except ValueError:
                    pass
                print(f"\n  Jev HTTP {exc.code}; retrying in {delay:.0f}s", flush=True)
                time.sleep(delay)
            except OSError as exc:  # URLError, timeouts, SSL errors, resets.
                if attempt == 5:
                    raise RuntimeError(f"Jev network error: {exc}") from exc
                print(f"\n  Jev network error ({exc}); retrying", flush=True)
                time.sleep(min(60, 2 ** attempt))
        raise AssertionError("unreachable")

    def ask(self, items: list[tuple[str, Image.Image, str]], label: str) -> dict[str, float]:
        """items: (cache_key, picture, instructions). Returns key -> probability."""
        out = {k: self.cache[k] for k, _, _ in items if k in self.cache}
        self.cache_hits += len(out)
        todo = [it for it in items if it[0] not in out]
        batches = [todo[s:s + self.batch_size] for s in range(0, len(todo), self.batch_size)]
        done = 0

        def run(batch):
            assets, questions, keys = {}, {}, {}
            for n, (key, picture, text) in enumerate(batch):
                ref = str(uuid.uuid4())
                assets[ref] = {"type": "image", "format": "png",
                               "data_base64": encode_png(picture)}
                questions[f"q{n}"] = {
                    "type": "noul",
                    "instructions": text.format(ref=ref),
                    "criteria": {"true": "Yes, it belongs together exactly like this.",
                                 "false": "No, it does not belong together like this."},
                }
                keys[f"q{n}"] = key
            response = self._post({"model": MODEL, "assets": assets, "questions": questions,
                                   "state": "Evaluate each image puzzle question independently."})
            result = {}
            for q, key in keys.items():
                p = response.get("answers", {}).get(q, {}).get("noul")
                if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
                    raise RuntimeError(f"Invalid Jev answer for {key}: {response.get('answers', {}).get(q)!r}")
                result[key] = float(p)
            return result

        if batches:
            with ThreadPoolExecutor(self.workers) as pool:
                for result in pool.map(run, batches):
                    with self.lock:
                        self.cache.update(result)
                        self.questions += len(result)
                        self._save()
                    out.update(result)
                    done += len(result)
                    print(f"  {label}: {done}/{len(todo)} new Jev answers "
                          f"({len(items) - len(todo)} from cache)", end="\r", flush=True)
            print()
        else:
            print(f"  {label}: all {len(items)} answers from cache")
        return out

    def score_pairs(self, pieces: list[Image.Image], axis: str, pairs: set[Pair]) -> Scores:
        place = ("side by side, first piece on the LEFT" if axis == "H"
                 else "stacked, first piece on TOP")
        text = ("Inspect this picture: {ref}. It shows the seam where two pieces of a "
                f"cut-up photograph were placed {place}. Gray padding outside is not part "
                "of the photo. Were these two pieces next to each other in the original "
                "photograph, in exactly this placement? Check that lines, edges, textures, "
                "objects, shading and colors continue smoothly across the seam. "
                "Similar colors alone are not enough.")
        hashes = [tile_hash(p) for p in pieces]
        items, keymap = [], {}
        for i, j in sorted(pairs):
            key = f"{MODEL}|seam-v1|{axis}|{hashes[i]}|{hashes[j]}"
            keymap[i, j] = key
            items.append((key, seam_preview(pieces[i], pieces[j], axis), text))
        answers = self.ask(items, f"Jev {axis}")
        return {pair: answers[key] for pair, key in keymap.items()}

    def judge_layouts(self, pieces, layouts) -> list[float]:
        text = ("Inspect this picture: {ref}. It is a photograph that was cut into a grid "
                "of pieces and put back together. Gray padding outside is not part of it. "
                "Is every piece in its correct place, so the picture looks like one "
                "coherent, natural photograph with no visible jumps between pieces?")
        items = []
        for layout in layouts:
            key = f"{MODEL}|layout-v1|" + "|".join(tile_hash(pieces[k]) for k in layout)
            items.append((key, fit_preview(render_layout(pieces, layout)), text))
        answers = self.ask(items, "Jev final check")
        return [answers[key] for key, _, _ in items]


# ---------------------------- whole-grid search -----------------------------
def beam_search(H: Scores, V: Scores, n: int, width: int = BEAM_WIDTH,
                top: int = TOP_LAYOUTS, history: list | None = None
                ) -> list[tuple[float, tuple[int, ...]]]:
    """Fill the grid row by row, keeping the `width` best partial layouts.

    The score of a layout is the sum of log scores of all its seams
    (12 horizontal + 12 vertical for 4x4). Returns the best `top` layouts.
    If `history` is a list, the best partial layout after each placed cell is
    appended to it, which shows how the search's front-runner changes.
    """
    rows, cols = grid_shape(n)
    logH = {k: math.log(max(v, 1e-9)) for k, v in H.items()}
    logV = {k: math.log(max(v, 1e-9)) for k, v in V.items()}
    beams: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    for cell in range(n):
        r, c = divmod(cell, cols)
        grown = []
        for score, layout in beams:
            used = set(layout)
            for k in range(n):
                if k in used:
                    continue
                s = score
                if c:
                    s += logH[layout[-1], k]
                if r:
                    s += logV[layout[-cols], k]
                grown.append((s, layout + (k,)))
        grown.sort(key=lambda t: -t[0])
        beams = grown[:width]
        if history is not None:
            history.append((beams[0][0], beams[0][1], len(beams)))
    return beams[:top]


def combine(pixel: Scores, jev: Scores | None, weight: float) -> Scores:
    """Weighted geometric mean of pixel and Jev scores (unasked pairs get UNASKED_JEV)."""
    if jev is None or weight <= 0:
        return dict(pixel)
    return {pair: math.exp((1 - weight) * math.log(max(p, 1e-9))
                           + weight * math.log(max(jev.get(pair, UNASKED_JEV), 1e-9)))
            for pair, p in pixel.items()}


def solve(pieces: list[Image.Image], mode: str = "pixel", jev: JevClient | None = None,
          k: int = SHORTLIST_K, weight: float = JEV_WEIGHT, final_check: bool = False,
          verbose: bool = True) -> dict:
    """Return {'layout', 'image', 'margin', 'top', 'scores'} for mode pixel|jev|combined."""
    n = len(pieces)
    if n != 16:
        raise ValueError("This version is tuned and tested for 16 pieces only.")
    if any(p.size != pieces[0].size for p in pieces):
        raise ValueError("All pieces must be the same size.")
    log = print if verbose else (lambda *a, **kw: None)
    pixel_scorer = PixelScorer()
    pix = {ax: pixel_scorer.score(pieces, ax) for ax in "HV"}
    final = {}
    asked = {}
    for ax in "HV":
        if mode == "pixel":
            final[ax] = pix[ax]
            continue
        if jev is None:
            raise ValueError("Jev modes need a JevClient.")
        pairs = (set(itertools.permutations(range(n), 2)) if mode == "jev"
                 else shortlist(pix[ax], n, k))
        log(f"{ax}: asking Jev about {len(pairs)} of {n * (n - 1)} pairs")
        asked[ax] = jev.score_pairs(pieces, ax, pairs)
        if mode == "jev":
            final[ax] = asked[ax]
        else:
            final[ax] = combine(pix[ax], asked[ax], weight)
    history: list = []
    top = beam_search(final["H"], final["V"], n, history=history)
    margin = top[0][0] - top[1][0] if len(top) > 1 else float("inf")
    log(f"Best layout log-score {top[0][0]:.2f}; lead over runner-up {margin:.2f}")
    chosen = top[0][1]
    if final_check and jev is not None:
        verdicts = jev.judge_layouts(pieces, [lay for _, lay in top])
        for (s, _), v in zip(top, verdicts):
            log(f"  candidate log-score {s:.2f}  Jev whole-picture {v:.2f}")
        chosen = max(zip(verdicts, [s for s, _ in top], [lay for _, lay in top]))[2]
    return {"layout": chosen, "image": render_layout(pieces, chosen), "margin": margin,
            "top": top, "scores": final, "pixel": pix, "jev": asked, "history": history,
            "mode": mode}



# ---------------------------- step-by-step output ----------------------------
def _font(size: int):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _score_color(p: float) -> tuple[int, int, int]:
    """Red (0) -> yellow (0.5) -> green (1)."""
    p = min(1.0, max(0.0, p))
    return (int(220 * min(1, 2 * (1 - p))), int(190 * min(1, 2 * p)), 40)


def _board(pieces, cells, rows, cols, gap=0, label=True, bg=(235, 238, 243)):
    """Draw pieces[cells[i]] into grid cell i (None = empty slot)."""
    from PIL import ImageDraw
    w, h = pieces[0].size
    out = Image.new("RGB", (cols * w + (cols + 1) * gap, rows * h + (rows + 1) * gap), bg)
    d = ImageDraw.Draw(out)
    f = _font(max(12, h // 7))
    for i, k in enumerate(cells):
        r, c = divmod(i, cols)
        x, y = gap + c * (w + gap), gap + r * (h + gap)
        if k is None:
            d.rectangle((x, y, x + w - 1, y + h - 1), outline=(180, 185, 195), width=2)
            continue
        out.paste(pieces[k], (x, y))
        if label:
            d.rectangle((x + 3, y + 3, x + 3 + f.size * 1.6, y + 5 + f.size), fill=(0, 0, 0))
            d.text((x + 5, y + 3), str(k), fill=(255, 255, 255), font=f)
    return out


def _seams(img, layout, H, V, rows, cols, w, h):
    """Overlay each seam as a coloured line (green = confident, red = doubtful)."""
    from PIL import ImageDraw
    img = img.copy()
    d = ImageDraw.Draw(img)
    t = max(2, min(w, h) // 30)
    for cell, k in enumerate(layout):
        r, c = divmod(cell, cols)
        if c + 1 < cols and cell + 1 < len(layout):
            x = (c + 1) * w
            d.line((x, r * h + t, x, (r + 1) * h - t), fill=_score_color(H[k, layout[cell + 1]]), width=t)
        if r + 1 < rows and cell + cols < len(layout):
            y = (r + 1) * h
            d.line((c * w + t, y, (c + 1) * w - t, y), fill=_score_color(V[k, layout[cell + cols]]), width=t)
    return img


def _titled(img: Image.Image, title: str, subtitle: str = "") -> Image.Image:
    from PIL import ImageDraw
    f1, f2 = _font(22), _font(15)
    bar = 40 + (24 if subtitle else 0)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    text_w = 20 + max(probe.textlength(title, font=f1), probe.textlength(subtitle, font=f2))
    out = Image.new("RGB", (int(max(img.width, 640, text_w)), img.height + bar), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((10, 8), title, fill=(20, 24, 32), font=f1)
    if subtitle:
        d.text((10, 38), subtitle, fill=(80, 88, 100), font=f2)
    out.paste(img, ((out.width - img.width) // 2, bar))
    return out


def _candidates_sheet(pieces, scores, axis, n, k=3):
    """For every tile, its top-k partners in one direction, with their scores."""
    from PIL import ImageDraw
    w, h = pieces[0].size
    s = 96 / max(w, h)
    tw, th = max(1, round(w * s)), max(1, round(h * s))
    small = [p.resize((tw, th), RESAMPLE) for p in pieces]
    f = _font(13)
    cols_per_row = 2
    block_w, block_h = (k + 1) * (tw + 8) + 60, th + 26
    out = Image.new("RGB", (cols_per_row * block_w + 10,
                            math.ceil(n / cols_per_row) * block_h + 10), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for t in range(n):
        bx, by = 10 + (t % cols_per_row) * block_w, 10 + (t // cols_per_row) * block_h
        out.paste(small[t], (bx, by))
        d.text((bx, by + th + 2), f"tile {t}", fill=(20, 24, 32), font=f)
        d.text((bx + tw + 8, by + th // 2 - 8), "→" if axis == "H" else "↓", fill=(20, 24, 32), font=_font(18))
        ranked = sorted((j for j in range(n) if j != t), key=lambda j: -scores[t, j])[:k]
        for rank, j in enumerate(ranked):
            x = bx + tw + 36 + rank * (tw + 8)
            out.paste(small[j], (x, by))
            d.rectangle((x - 2, by - 2, x + tw + 1, by + th + 1), outline=_score_color(scores[t, j]), width=3)
            d.text((x, by + th + 2), f"{j}: {scores[t, j]:.2f}", fill=(20, 24, 32), font=f)
    return out


def save_steps(original, pieces: list[Image.Image], seed: int, res: dict,
               out_dir: Path) -> None:
    """Pictures of each solving step plus trace.json for replay in a UI.

    01 cut into a grid, 02 scrambled, 03/04 each tile's best right/below
    partners, 05_xx the grid filling in (the search's front-runner after each
    placed cell), 06 final vs runner-up with seams coloured by confidence.
    """
    folder = out_dir / "steps"
    folder.mkdir(parents=True, exist_ok=True)
    n = len(pieces)
    rows, cols = grid_shape(n)
    w, h = pieces[0].size
    order = list(range(n))
    random.Random(seed).shuffle(order)  # pieces[k] came from original cell order[k]
    home = [None] * n
    for k, cell in enumerate(order):
        home[cell] = k
    H, V = res["scores"]["H"], res["scores"]["V"]
    gap = max(4, w // 25)

    _titled(_board(pieces, home, rows, cols, gap, label=False),
            "Step 1: cut into a 4x4 grid").save(folder / "01_cut.png")
    _titled(_board(pieces, list(range(n)), rows, cols, gap),
            "Step 2: scrambled", "Each piece gets a number; the solver never sees the original order"
            ).save(folder / "02_scrambled.png")
    src = "pixel + Jev" if res["mode"] == "combined" else res["mode"]
    _titled(_candidates_sheet(pieces, H, "H", n), "Step 3: best right-hand neighbours for each piece",
            f"Top 3 by {src} score; border green = confident, red = doubtful").save(folder / "03_candidates_right.png")
    _titled(_candidates_sheet(pieces, V, "V", n), "Step 4: best neighbours below each piece",
            f"Top 3 by {src} score").save(folder / "04_candidates_below.png")

    frames = []
    prev = None
    for step, (score, layout, kept) in enumerate(res["history"], 1):
        cells = list(layout) + [None] * (n - len(layout))
        changed = prev is not None and tuple(layout[:len(prev)]) != tuple(prev)
        img = _board(pieces, cells, rows, cols, 0)
        img = _seams(img, layout, H, V, rows, cols, w, h)
        note = "  - search changed its mind about earlier pieces" if changed else ""
        frame = _titled(img, f"Step 5.{step}: placing piece {step} of {n}",
                        f"Best of {kept} partial layouts kept; log-score {score:.2f}{note}")
        frame.save(folder / f"05_{step:02d}_placing.png")
        frames.append(frame)
        prev = layout
    final_img = _seams(render_layout(pieces, res["layout"]), res["layout"], H, V, rows, cols, w, h)
    final = _titled(final_img, "Step 6: final answer",
                    f"Lead over runner-up: {res['margin']:.2f} (log-score); seam colour = confidence")
    final.save(folder / "06_final.png")
    if len(res["top"]) > 1:
        lay2 = res["top"][1][1]
        _titled(_seams(render_layout(pieces, lay2), lay2, H, V, rows, cols, w, h),
                "Runner-up layout", f"log-score {res['top'][1][0]:.2f}").save(folder / "06b_runner_up.png")
    frames.append(final)
    size = (max(f.width for f in frames), max(f.height for f in frames))
    frames = [ImageOps.pad(f, size, color=(255, 255, 255)) for f in frames]
    frames[0].save(folder / "solving.gif", save_all=True, append_images=frames[1:],
                   duration=[500] * (len(frames) - 1) + [2500], loop=0)

    trace = {
        "version": 1, "grid": [rows, cols], "piece_size": [w, h], "seed": seed,
        "mode": res["mode"],
        "shuffle": {"piece_to_original_cell": order},
        "scores": {ax: [[i, j, round(p, 4)] for (i, j), p in sorted(res["scores"][ax].items())]
                   for ax in "HV"},
        "jev_asked": {ax: [[i, j, round(p, 4)] for (i, j), p in sorted(res["jev"].get(ax, {}).items())]
                      for ax in "HV"},
        "search_steps": [{"step": i + 1, "layout": list(lay), "log_score": round(sc, 4),
                          "kept": kept} for i, (sc, lay, kept) in enumerate(res["history"])],
        "top_layouts": [{"layout": list(lay), "log_score": round(sc, 4)} for sc, lay in res["top"]],
        "final_layout": list(res["layout"]), "margin": round(res["margin"], 4),
    }
    (folder / "trace.json").write_text(json.dumps(trace))
    for k, p in enumerate(pieces):  # individual pieces, for the future UI
        (folder / "pieces").mkdir(exist_ok=True)
        p.save(folder / "pieces" / f"piece_{k:02d}.png")
    print(f"Step-by-step pictures, solving.gif and trace.json saved in {folder}")

# ------------------------------- evaluation ---------------------------------
def evaluate_solution(original, reconstructed: Image.Image, n: int = N_PIECES,
                      verbose: bool = True) -> dict:
    """Compare the result with the original, only after solving.

    Reports two numbers:
    - position accuracy: tiles in exactly the right cell.
    - neighbour accuracy: adjacent tile pairs that were also adjacent, in the
      same direction, in the original. This gives credit for correct chunks
      that are shifted, e.g. a whole correct row placed one row too low.
    """
    src = load_rgb(original)
    rows, cols = grid_shape(n)
    tw, th = src.width // cols, src.height // rows
    got = reconstructed.convert("RGB")
    if got.size != (tw * cols, th * rows):
        raise ValueError(f"Expected {(tw * cols, th * rows)}, got {got.size}")
    def cell(img, r, c):
        return img.crop((c * tw, r * th, (c + 1) * tw, (r + 1) * th)).tobytes()
    home = {}
    for r in range(rows):
        for c in range(cols):
            home.setdefault(cell(src, r, c), (r, c))
    where = [[home.get(cell(got, r, c)) for c in range(cols)] for r in range(rows)]
    grid = [[where[r][c] == (r, c) for c in range(cols)] for r in range(rows)]
    correct = sum(map(sum, grid))
    good_nb = total_nb = 0
    for r in range(rows):
        for c in range(cols):
            a = where[r][c]
            if c + 1 < cols:
                total_nb += 1
                b = where[r][c + 1]
                good_nb += bool(a and b and b == (a[0], a[1] + 1))
            if r + 1 < rows:
                total_nb += 1
                b = where[r + 1][c]
                good_nb += bool(a and b and b == (a[0] + 1, a[1]))
    result = {"correct_pieces": correct, "total_pieces": n,
              "accuracy": 100 * correct / n, "perfect": correct == n,
              "neighbour_accuracy": 100 * good_nb / total_nb, "correct_grid": grid}
    if verbose:
        print("\nPuzzle evaluation")
        print(f"  Correct pieces: {correct}/{n} ({result['accuracy']:.1f}%)")
        print(f"  Correct neighbours: {good_nb}/{total_nb} ({result['neighbour_accuracy']:.1f}%)")
        print(f"  Perfect reconstruction: {result['perfect']}")
        for row in grid:
            print("   ", " ".join("OK" if ok else "XX" for ok in row))
    return result


# --------------------------------- tests ------------------------------------
def self_test() -> None:
    from unittest.mock import patch
    import ssl
    import tempfile

    rng = random.Random(123)
    texture = Image.new("RGB", (17, 17))
    texture.putdata([tuple(rng.randrange(256) for _ in range(3)) for _ in range(289)])
    original = texture.resize((400, 400), Image.Resampling.BICUBIC)
    tiles = split_image(original, 16, seed=42)

    res = solve(tiles, "pixel", verbose=False)
    assert evaluate_solution(original, res["image"], verbose=False)["perfect"]
    print("Pixel mode: perfect.")

    # Fake Jev: neutral 0.5 for everything, and one SSL error on the first request.
    order = list(range(16)); random.Random(42).shuffle(order)  # tiles[k] came from cell order[k]
    by_hash = {tile_hash(t): order[k] for k, t in enumerate(tiles)}
    state = {"calls": 0, "ssl_raised": False}

    def fake_urlopen(request, timeout):
        if not state["ssl_raised"]:
            state["ssl_raised"] = True
            raise ssl.SSLError("bad record mac (simulated)")
        state["calls"] += 1
        payload = json.loads(request.data)
        assert dict((k.lower(), v) for k, v in request.header_items())["authorization"] == "Bearer fake"
        answers = {}
        for q, spec in payload["questions"].items():
            answers[q] = {"type": "noul", "noul": 0.5}
        return io.BytesIO(json.dumps({"answers": answers, "usage": {"input_tokens": 10}}).encode())

    with tempfile.TemporaryDirectory() as tmp, patch(__name__ + ".urlopen", fake_urlopen), \
            patch(__name__ + ".time.sleep", lambda s: None):
        cache = Path(tmp) / "cache.json"
        client = JevClient("fake", cache)
        res = solve(tiles, "combined", client, verbose=False)
        assert state["ssl_raised"] and client.questions > 0
        first_calls = state["calls"]
        assert client.questions < 240, "combined mode must not ask about every pair"
        client2 = JevClient("fake", cache)
        solve(tiles, "combined", client2, verbose=False)
        assert state["calls"] == first_calls and client2.questions == 0, "cache not used"
        assert evaluate_solution(original, res["image"], verbose=False)["perfect"]
    print(f"Mocked Jev: SSL error retried, {client.questions} questions, rerun used cache only.")

    with tempfile.TemporaryDirectory() as tmp:
        save_steps(original, tiles, 42, solve(tiles, "pixel", verbose=False), Path(tmp))
        names = sorted(p.name for p in (Path(tmp) / "steps").iterdir())
        assert "solving.gif" in names and "trace.json" in names and "06_final.png" in names
        trace = json.loads((Path(tmp) / "steps" / "trace.json").read_text())
        assert len(trace["search_steps"]) == 16
    print("Step pictures and trace: passed.")

    swapped = render_layout(tiles, (res["layout"][1], res["layout"][0], *res["layout"][2:]))
    ev = evaluate_solution(original, swapped, verbose=False)
    assert ev["correct_pieces"] == 14 and not ev["perfect"]
    assert evaluate_layout(res["layout"], 42, verbose=False)["perfect"]
    d1 = damage_pieces(tiles, 2, 42)
    d2 = damage_pieces(tiles, 2, 42)
    assert [tile_hash(t) for t in d1] == [tile_hash(t) for t in d2], "damage must be repeatable"
    assert all(t.size == tiles[0].size for t in d1)
    print("Evaluation check: passed. No real API request was made.")


# ---------------------------------- main ------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", default=IMAGE_PATH)
    ap.add_argument("--mode", choices=["pixel", "jev", "combined"], default="pixel",
                    help="pixel: free. jev: Jev on all 480 pairs. combined: Jev on pixel shortlist")
    ap.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    ap.add_argument("--output", default=OUTPUT_DIR)
    ap.add_argument("--cache", default=CACHE_PATH, help="Jev answer cache file")
    ap.add_argument("--shortlist", type=int, default=SHORTLIST_K)
    ap.add_argument("--jev-weight", type=float, default=JEV_WEIGHT)
    ap.add_argument("--final-check", action="store_true",
                    help="Ask Jev to judge the top complete layouts (about 5 more questions)")
    ap.add_argument("--damage", type=int, choices=sorted(DAMAGE_LEVELS), default=0,
                    help="0 = clean digital cut; 1-3 = increasingly worn, noisy pieces")
    ap.add_argument("--no-steps", action="store_true",
                    help="Skip the step-by-step pictures and trace.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not Path(args.image).is_file():
        ap.error(f"Image not found: {args.image}")

    jev = None
    if args.mode != "pixel" or args.final_check:
        jev = JevClient(os.environ.get("TYPESAFE_API_KEY") or JEV_API_KEY, args.cache)
    pieces = damage_pieces(split_image(args.image, N_PIECES, args.seed), args.damage, args.seed)
    if args.damage:
        print(f"Damage level {args.damage}: noise, JPEG artifacts, worn edges applied to every piece")
    started = time.time()
    res = solve(pieces, args.mode, jev, args.shortlist, args.jev_weight, args.final_check)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    res["image"].save(out / "reconstructed.png")
    for rank, (_, layout) in enumerate(res["top"], 1):
        render_layout(pieces, layout).save(out / f"candidate_{rank}.png")
    if not args.no_steps:
        save_steps(args.image, pieces, args.seed, res, out)
    ev = evaluate_layout(res["layout"], args.seed)
    summary = {
        "image": str(args.image), "mode": args.mode, "seed": args.seed, "damage": args.damage,
        "shortlist": args.shortlist, "jev_weight": args.jev_weight,
        "final_check": args.final_check, "layout": res["layout"],
        "margin": res["margin"], "seconds": round(time.time() - started, 1),
        **{k: v for k, v in ev.items() if k != "correct_grid"},
    }
    if jev:
        summary.update(jev_new_questions=jev.questions, jev_cache_hits=jev.cache_hits,
                       jev_http_calls=jev.api_calls, jev_input_tokens=jev.input_tokens,
                       approx_cost_usd=round(jev.input_tokens * 0.042 / 1e6, 6))
        print(f"Jev: {jev.questions} new questions, {jev.cache_hits} from cache, "
              f"{jev.input_tokens:,} input tokens (about ${summary['approx_cost_usd']:.4f})")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(f"Saved {out / 'reconstructed.png'}, top candidates, and summary.json "
          f"({summary['seconds']}s)")


if __name__ == "__main__":
    main()
