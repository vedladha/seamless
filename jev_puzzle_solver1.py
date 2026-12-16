#!/usr/bin/env python3
"""Reassemble a shuffled image by recursively merging equal-sized groups.

Install: python -m pip install Pillow
Run:     python jev_puzzle_solver.py photo.jpg
Offline: python jev_puzzle_solver.py photo.jpg --mode edge
Test:    python jev_puzzle_solver.py --self-test

The puzzle is a regular rectangular grid with fixed orientations. Each round
joins all groups along one common axis, chosen by maximin perfect matching
(or specified by --order). This is a hierarchical heuristic, not an exhaustive
search over all possible final permutations.
"""
from __future__ import annotations

import argparse
import base64
import io
import itertools
import json
import math
import os
import random
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, ImageChops, ImageDraw, ImageOps, ImageStat

# --------------------------- EDIT THESE SETTINGS ----------------------------
JEV_API_KEY = ""
IMAGE_PATH = "input.jpg"
N_PIECES = 16
MODEL = "jev-1.14.0"
OUTPUT_DIR = "puzzle_output"
# ----------------------------------------------------------------------------

API_URL = "https://api.typesafe.ai/v1/systemone"
BATCH_SIZE = 8
MAX_ROUND_GROUPS = 16  # Exact matching is exponential; keep this demo bounded.
RESAMPLE = Image.Resampling.LANCZOS
Axis = str  # "H": left/right, "V": top/bottom
Pair = tuple[int, int]


@dataclass
class Group:
    image: Image.Image
    members: tuple[int, ...]  # Shuffled IDs only; no original coordinates.


class Scorer(Protocol):
    def score_pairs(self, groups: list[Group], axis: Axis) -> dict[Pair, float]:
        """Score every ordered pair (i, j), i != j, along the given axis."""


def grid_shape(n: int) -> tuple[int, int]:
    """Return the closest-to-square factorization (rows, columns) of n."""
    if n < 1:
        raise ValueError("N must be positive.")
    rows = math.isqrt(n)
    while n % rows:
        rows -= 1
    return rows, n // rows


def split_image(
    image: str | Path | Image.Image, n: int = N_PIECES, seed: int = 42
) -> list[Image.Image]:
    """Split into n equal rectangular tiles and shuffle; keep no position data.

    Crops at most rows-1 bottom pixels and columns-1 right pixels to make
    every tile exactly the same size. Does not rotate any piece.
    """
    if isinstance(image, Image.Image):
        source = ImageOps.exif_transpose(image).convert("RGB")
    else:
        with Image.open(image) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
    rows, cols = grid_shape(n)
    width, height = source.size
    tile_w, tile_h = width // cols, height // rows
    if min(tile_w, tile_h) < 1:
        raise ValueError("Image is too small for the requested grid.")
    pieces = [
        source.crop((c * tile_w, r * tile_h, (c + 1) * tile_w, (r + 1) * tile_h))
        for r in range(rows)
        for c in range(cols)
    ]
    random.Random(seed).shuffle(pieces)
    return pieces


def join_images(a: Image.Image, b: Image.Image, axis: Axis) -> Image.Image:
    """Join without a border or gap. A is left/top and B is right/bottom."""
    if a.size != b.size:
        raise ValueError("This balanced solver requires equal-sized groups.")
    w, h = a.size
    if axis == "H":
        merged = Image.new("RGB", (2 * w, h))
        merged.paste(a, (0, 0))
        merged.paste(b, (w, 0))
    elif axis == "V":
        merged = Image.new("RGB", (w, 2 * h))
        merged.paste(a, (0, 0))
        merged.paste(b, (0, h))
    else:
        raise ValueError("Axis must be H or V.")
    return merged


def api_preview(a: Image.Image, b: Image.Image, axis: Axis) -> Image.Image:
    """Preserve the full group context and fit within Jev image dimensions.

    Resize both groups together; pad only the outer canvas if necessary.
    The new seam is always exactly at the center on the join axis.
    """
    w, h = a.size
    factor = min(1024 / (2 * w if axis == "H" else w),
                 1024 / (2 * h if axis == "V" else h))
    # Downscale very large images, upscale small images only as needed.
    long_side = max(2 * w if axis == "H" else w,
                    2 * h if axis == "V" else h)
    factor = min(factor, max(1.0, 560 / long_side))
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    merged = join_images(a.resize(size, RESAMPLE), b.resize(size, RESAMPLE), axis)
    canvas = Image.new("RGB", (max(280, merged.width), max(280, merged.height)),
                       (127, 127, 127))
    canvas.paste(merged, ((canvas.width - merged.width) // 2,
                          (canvas.height - merged.height) // 2))
    return canvas


def encode_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class JevScorer:
    """Use TypeSafe's image assets and independent Noul questions."""
    def __init__(self, api_key: str, batch_size: int = BATCH_SIZE):
        if not api_key.strip():
            raise ValueError("Fill in JEV_API_KEY or set TYPESAFE_API_KEY first.")
        if not 1 <= batch_size <= 16:
            raise ValueError("Batch size must be between 1 and 16.")
        self.api_key = api_key.strip()
        self.batch_size = batch_size
        self.input_tokens = 0
        self.api_calls = 0
        self.evaluations = 0

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            API_URL, data=body, method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "TypeSafe-Danger-Zone-Images": "true",
            },
        )
        for attempt in range(6):
            try:
                with urlopen(request, timeout=120) as response:
                    result = json.load(response)
                self.api_calls += 1
                usage = result.get("usage", {})
                self.input_tokens += int(usage.get("input_tokens", 0))
                return result
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:1200]
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 5:
                    raise RuntimeError(
                        f"Jev HTTP {exc.code}: {detail}"
                    ) from exc
                delay = min(60, 2 ** attempt)
                header = exc.headers.get("Retry-After")
                if header:
                    try:
                        delay = max(delay, float(header))
                    except ValueError:
                        pass
                print(f"  Jev HTTP {exc.code}; retrying in {delay:.1f}s", flush=True)
                time.sleep(delay)
            except (URLError, TimeoutError, OSError) as exc:
                if attempt == 5:
                    raise RuntimeError(f"Jev network error: {exc}") from exc
                time.sleep(min(60, 2 ** attempt))
        raise AssertionError("Retry loop ended unexpectedly.")

    def _score_batch(
        self, groups: list[Group], axis: Axis, pairs: list[Pair]
    ) -> dict[Pair, float]:
        assets = {}
        questions = {}
        keys = {}
        orientation = (
            "vertical seam exactly halfway across the picture"
            if axis == "H" else
            "horizontal seam exactly halfway down the picture"
        )
        for i, j in pairs:
            key = f"pair_{i}_{j}"
            ref = str(uuid.uuid4())
            preview = api_preview(groups[i].image, groups[j].image, axis)
            assets[ref] = {
                "type": "image", "format": "png",
                "data_base64": encode_png(preview),
            }
            # Images live in each question, rather than the shared state,
            # so unrelated candidate pictures are not shown to that question.
            questions[key] = {
                "type": "noul",
                "instructions": (
                    f"Inspect this candidate photograph: {ref}. "
                    f"Two image groups were joined at the {orientation}. "
                    "Ignore any gray padding on the outside. "
                    "Are the two groups actual adjacent regions of the same "
                    "original photograph in exactly this relative placement? "
                    "Look for coherent continuation of edges, lines, textures, "
                    "objects, lighting and colors across the entire central seam. "
                    "Do not accept a pair merely because its colors are similar."
                ),
                "criteria": {
                    "true": "The central join is consistent with its original placement.",
                    "false": "The central join is inconsistent or does not plausibly belong together.",
                },
            }
            keys[key] = (i, j)
        try:
            response = self._post({
                "model": MODEL,
                "state": "Evaluate each proposed image puzzle join independently.",
                "assets": assets,
                "questions": questions,
            })
        except RuntimeError as exc:
            # Large PNG payloads or context limits: retry as smaller batches.
            if len(pairs) > 1 and (
                "HTTP 413" in str(exc) or "max_tokens_exceeded" in str(exc)
                or "HTTP 400" in str(exc) and "limit" in str(exc).lower()
            ):
                mid = len(pairs) // 2
                return (self._score_batch(groups, axis, pairs[:mid]) |
                        self._score_batch(groups, axis, pairs[mid:]))
            raise

        scores = {}
        answers = response.get("answers", {})
        for key, pair in keys.items():
            answer = answers.get(key, {})
            probability = answer.get("noul")
            if (isinstance(probability, bool)
                    or not isinstance(probability, (int, float))
                    or not math.isfinite(probability)
                    or not 0 <= probability <= 1):
                raise RuntimeError(f"Invalid or missing Jev Noul answer for {key}: {answer!r}")
            scores[pair] = float(probability)
        self.evaluations += len(scores)
        return scores

    def score_pairs(self, groups: list[Group], axis: Axis) -> dict[Pair, float]:
        pairs = list(itertools.permutations(range(len(groups)), 2))
        result = {}
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            result.update(self._score_batch(groups, axis, batch))
            print(f"  {axis}: scored {len(result)}/{len(pairs)}",
                  end="\r", flush=True)
        print(f"  {axis}: scored {len(result)}/{len(pairs)} (Jev)")
        return result


class EdgeScorer:
    """Offline baseline for testing the solver; never contacts Jev."""
    def score_pairs(self, groups: list[Group], axis: Axis) -> dict[Pair, float]:
        scores = {}
        for i, j in itertools.permutations(range(len(groups)), 2):
            a, b = groups[i].image, groups[j].image
            w, h = a.size
            if axis == "H":
                edge_a, edge_b = a.crop((w-1, 0, w, h)), b.crop((0, 0, 1, h))
            else:
                edge_a, edge_b = a.crop((0, h-1, w, h)), b.crop((0, 0, w, 1))
            error = sum(ImageStat.Stat(ImageChops.difference(edge_a, edge_b)).mean) / 3
            scores[i, j] = math.exp(-error / 35)
        return scores


def best_matching(
    scores: dict[Pair, float], n: int
) -> tuple[tuple[float, ...], list[Pair]]:
    """Exact lexicographic maximin perfect matching for this round only.

    Each pair is directed; choose whichever orientation scores better.
    Sort the selected pair scores ascending and maximize that tuple:
    first maximize the weakest merge, then the second-weakest, and so on.
    Adding the same merge score to two sorted tuples preserves their order,
    so the bitmask dynamic program can still find the exact optimum.
    """
    if n % 2:
        raise ValueError("Perfect matching requires an even number of groups.")
    expected = n * (n - 1)
    if len(scores) != expected:
        raise ValueError(f"Expected {expected} ordered pair scores.")

    @lru_cache(maxsize=None)
    def dp(mask: int) -> tuple[tuple[float, ...], tuple[Pair, ...]]:
        if not mask:
            return (), ()
        bit = mask & -mask
        i = bit.bit_length() - 1
        rest = mask ^ bit
        best: tuple[tuple[float, ...], tuple[Pair, ...]] | None = None
        for j in range(n):
            jbit = 1 << j
            if not rest & jbit:
                continue
            pair = (i, j) if scores[i, j] >= scores[j, i] else (j, i)
            remaining_scores, remaining_pairs = dp(rest ^ jbit)
            value = tuple(sorted((scores[pair], *remaining_scores)))
            if best is None or value > best[0]:
                best = value, (pair,) + remaining_pairs
        assert best is not None
        return best

    value, pairs = dp((1 << n) - 1)
    return value, list(pairs)


def save_stage(groups: list[Group], output_dir: Path, stage: int) -> None:
    """Save contact sheet plus each separately assembled group at full size."""
    count = len(groups)
    folder = output_dir / f"stage_{stage:02d}_{count:02d}_groups"
    folder.mkdir(parents=True, exist_ok=True)
    if count == 1:
        groups[0].image.save(folder / "group_01.png")
        return
    columns = min(4, count)
    rows = math.ceil(count / columns)
    cell_w, cell_h = 288, 260
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), (224, 228, 235))
    draw = ImageDraw.Draw(sheet)
    for index, group in enumerate(groups):
        group.image.save(folder / f"group_{index+1:02d}.png")
        preview = ImageOps.contain(group.image, (cell_w - 20, cell_h - 28), RESAMPLE)
        x = (index % columns) * cell_w + (cell_w - preview.width) // 2
        y = (index // columns) * cell_h + 8
        sheet.paste(preview, (x, y))
        draw.text(((index % columns) * cell_w + 10,
                   (index // columns) * cell_h + cell_h - 19),
                  f"Group {index+1} ({len(group.members)} tiles)", fill=(37, 43, 54))
    sheet.save(folder / "overview.png")


def solve_puzzle(
    pieces: list[Image.Image],
    scorer: Scorer | None = None,
    output_dir: str | Path | None = OUTPUT_DIR,
    order: str = "auto",
) -> Image.Image:
    """Recursively assemble 16 -> 8 -> 4 -> 2 -> 1 groups.

    Supports 1, 2, 4, 8 and 16 pieces. At every stage, evaluate all ordered
    pairings along each still-valid axis and choose the maximin matching.
    No original image or tile positions are used.

    order="auto": choose a common merge axis at every stage.
    order="HVHV": specify axes (example for 16), useful for experiments.
    """
    n = len(pieces)
    if n < 1 or n & (n - 1) or n > MAX_ROUND_GROUPS:
        raise ValueError("Balanced solver supports 1, 2, 4, 8 or 16 pieces.")
    if any(p.size != pieces[0].size for p in pieces):
        raise ValueError("All input pieces must have identical dimensions.")
    rows, cols = grid_shape(n)
    h_left, v_left = cols.bit_length() - 1, rows.bit_length() - 1
    order = order.upper()
    if order != "AUTO" and (len(order) != h_left + v_left
                            or order.count("H") != h_left
                            or order.count("V") != v_left):
        raise ValueError(f"--order must contain {h_left} H and {v_left} V, or auto.")
    if scorer is None:
        scorer = JevScorer(os.environ.get("TYPESAFE_API_KEY") or JEV_API_KEY)
    destination = Path(output_dir) if output_dir is not None else None
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
    groups = [Group(piece.convert("RGB"), (i,)) for i, piece in enumerate(pieces)]
    if destination:
        save_stage(groups, destination, 0)

    def assemble_round(
        current: list[Group], horizontal_left: int, vertical_left: int, stage: int
    ) -> Group:
        if len(current) == 1:
            return current[0]

        print(f"\nRound {stage}: {len(current)} -> {len(current)//2} groups")
        if order == "AUTO":
            axes = (["H"] if horizontal_left else []) + (["V"] if vertical_left else [])
        else:
            axes = [order[stage - 1]]

        options = []
        for axis in axes:
            scores = scorer.score_pairs(current, axis)
            match_scores, matching = best_matching(scores, len(current))
            options.append((match_scores, axis, matching, scores))
            print(f"  {axis} best minimum score: {match_scores[0]:.3f} "
                  f"(weakest to strongest: {', '.join(f'{p:.3f}' for p in match_scores)})")

        match_scores, axis, matching, scores = max(options, key=lambda option: option[0])
        print(f"  Selected {'horizontal' if axis == 'H' else 'vertical'} merges "
              f"(minimum score: {match_scores[0]:.3f})")
        merged_groups = []
        for i, j in matching:
            score = scores[i, j]
            a, b = current[i], current[j]
            print(f"    {a.members} + {b.members}: {score:.3f}")
            if score < 0.5:
                print("    Warning: weak match; forced to merge by the balanced schedule.")
            merged_groups.append(Group(join_images(a.image, b.image, axis),
                                       a.members + b.members))

        if destination:
            save_stage(merged_groups, destination, stage)
        return assemble_round(
            merged_groups, horizontal_left - (axis == "H"),
            vertical_left - (axis == "V"), stage + 1
        )

    result = assemble_round(groups, h_left, v_left, 1).image
    if destination:
        result.save(destination / "reconstructed.png")
    return result


def evaluate_solution(
    original_path: str | Path | Image.Image,
    reconstructed: Image.Image,
    n: int = N_PIECES,
) -> dict:
    """Compare each tile position to the known original, after solving.

    Match split_image's EXIF handling and equal-tile cropping exactly.
    Identical-looking tiles are indistinguishable by image pixels.
    The original is never passed to the solver or used to select matches.
    """
    if isinstance(original_path, Image.Image):
        original = ImageOps.exif_transpose(original_path).convert("RGB")
    else:
        with Image.open(original_path) as opened:
            original = ImageOps.exif_transpose(opened).convert("RGB")
    rows, cols = grid_shape(n)
    tile_w, tile_h = original.width // cols, original.height // rows
    expected_size = (tile_w * cols, tile_h * rows)
    reconstructed = reconstructed.convert("RGB")
    if min(tile_w, tile_h) < 1 or reconstructed.size != expected_size:
        raise ValueError(
            f"Expected reconstructed dimensions {expected_size}; "
            f"got {reconstructed.size}."
        )
    original = original.crop((0, 0, *expected_size))
    correct_grid = []
    for r in range(rows):
        row = []
        for c in range(cols):
            box = (c * tile_w, r * tile_h, (c + 1) * tile_w, (r + 1) * tile_h)
            row.append(original.crop(box).tobytes() == reconstructed.crop(box).tobytes())
        correct_grid.append(row)
    correct = sum(sum(row) for row in correct_grid)
    accuracy = 100 * correct / n
    perfect = correct == n
    print("\nPuzzle evaluation")
    print(f"  Correct pieces: {correct}/{n}")
    print(f"  Accuracy: {accuracy:.2f}%")
    print(f"  Perfect reconstruction: {perfect}")
    print("  Position grid (OK = correct, XX = misplaced):")
    for row in correct_grid:
        print("   ", " ".join("OK" if matched else "XX" for matched in row))
    return {
        "correct_pieces": correct,
        "total_pieces": n,
        "accuracy": accuracy,
        "perfect": perfect,
        "correct_grid": correct_grid,
    }


def self_test() -> None:
    """Verify splitting, matching, recursion and API serialization offline."""
    from unittest.mock import patch

    # Smooth, aperiodic synthetic photo: adjacent boundaries are distinctive.
    rng = random.Random(123)
    texture = Image.new("RGB", (17, 17))
    texture.putdata([tuple(rng.randrange(256) for _ in range(3))
                     for _ in range(17 * 17)])
    original = texture.resize((400, 400), Image.Resampling.BICUBIC)
    tiles = split_image(original, 16, seed=42)
    assert len(tiles) == 16 and all(p.size == (100, 100) for p in tiles)
    assert ImageChops.difference(tiles[0], original.crop((0, 0, 100, 100))).getbbox()

    # Check DP prefers the optimal pairing set rather than just the best edge.
    scores = {(i, j): 0.01 for i, j in itertools.permutations(range(4), 2)}
    scores[0, 1] = 0.99
    scores[2, 3] = 0.1
    scores[0, 2] = 0.85
    scores[1, 3] = 0.85
    _, pairs = best_matching(scores, 4)
    assert set(pairs) == {(0, 2), (1, 3)}

    # User's example: maximin prefers option 3 even though option 2 has
    # a higher geometric mean.
    scores = {(i, j): 0.01 for i, j in itertools.permutations(range(4), 2)}
    scores.update({
        (0, 1): 0.95, (2, 3): 0.20,
        (0, 2): 0.70, (1, 3): 0.42,
        (0, 3): 0.51, (1, 2): 0.48,
    })
    objective, pairs = best_matching(scores, 4)
    assert objective == (0.48, 0.51) and set(pairs) == {(0, 3), (1, 2)}
    print("Maximin matching: selected option 3 (weakest score 0.48).")

    # Ties on the weakest match are resolved using the next weakest match.
    scores[0, 2], scores[1, 3] = 0.70, 0.48
    objective, pairs = best_matching(scores, 4)
    assert objective == (0.48, 0.70) and set(pairs) == {(0, 2), (1, 3)}

    reconstructed = solve_puzzle(tiles, EdgeScorer(), output_dir=None)
    assert reconstructed.size == original.size
    assert ImageChops.difference(reconstructed, original).getbbox() is None
    print("\nOffline reconstruction: pixel-perfect.")
    assert evaluate_solution(original, reconstructed, 16)["correct_pieces"] == 16

    # Swapping two distinct tiles gives exactly 14/16 correct positions.
    swapped = reconstructed.copy()
    swapped.paste(reconstructed.crop((100, 0, 200, 100)), (0, 0))
    swapped.paste(reconstructed.crop((0, 0, 100, 100)), (100, 0))
    evaluation = evaluate_solution(original, swapped, 16)
    assert evaluation["correct_pieces"] == 14 and evaluation["accuracy"] == 87.5
    assert not evaluation["perfect"]

    # Verify request shape and typed response parsing with mocked HTTP.
    groups = [Group(tile, (i,)) for i, tile in enumerate(tiles[:2])]
    def fake_urlopen(request, timeout):
        payload = json.loads(request.data)
        headers = {k.lower(): v for k, v in request.header_items()}
        assert headers["typesafe-danger-zone-images"] == "true"
        assert headers["authorization"] == "Bearer fake-test-key"
        assert len(payload["assets"]) == 2
        for ref, asset in payload["assets"].items():
            with Image.open(io.BytesIO(base64.b64decode(asset["data_base64"]))) as img:
                assert 280 <= img.width <= 1568 and 280 <= img.height <= 1568
            assert sum(ref in q["instructions"] for q in payload["questions"].values()) == 1
        answer = {
            "answers": {key: {"type": "noul", "noul": 0.75}
                        for key in payload["questions"]},
            "usage": {"input_tokens": 1200},
        }
        return io.BytesIO(json.dumps(answer).encode())

    jev = JevScorer("fake-test-key")
    with patch(__name__ + ".urlopen", fake_urlopen):
        assert jev.score_pairs(groups, "H") == {(0, 1): 0.75, (1, 0): 0.75}
        assert jev.input_tokens == 1200 and jev.api_calls == 1 and jev.evaluations == 2
    print("Mocked Jev API test: passed. No real API request was made.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", nargs="?", default=IMAGE_PATH, help="Input image path")
    parser.add_argument("--pieces", type=int, default=N_PIECES, help="1, 2, 4, 8 or 16")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    parser.add_argument("--output", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--mode", choices=["jev", "edge"], default="jev",
                        help="Jev image scoring or offline pixel-edge baseline")
    parser.add_argument("--order", default="auto", help="auto or e.g. HVHV for 16 pieces")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Independent Jev questions per HTTP request (1–16)")
    parser.add_argument("--self-test", action="store_true", help="Run offline tests and exit")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.pieces not in (1, 2, 4, 8, 16):
        parser.error("--pieces must be 1, 2, 4, 8 or 16")
    if not Path(args.image).is_file():
        parser.error(f"Image not found: {args.image}")

    # Orchestrator: create shuffled pieces, then reconstruct from pieces alone.
    scorer: Scorer
    if args.mode == "jev":
        key = os.environ.get("TYPESAFE_API_KEY") or JEV_API_KEY
        if not key.strip():
            parser.error("Paste your key into JEV_API_KEY or set TYPESAFE_API_KEY.")
        scorer = JevScorer(key, batch_size=args.batch_size)
    else:
        scorer = EdgeScorer()
    pieces = split_image(args.image, args.pieces, args.seed)
    result = solve_puzzle(pieces, scorer, output_dir=args.output, order=args.order)

    print(f"\nSaved {Path(args.output) / 'reconstructed.png'} ({result.width}x{result.height})")
    evaluate_solution(args.image, result, args.pieces)
    if isinstance(scorer, JevScorer):
        print(f"Jev: {scorer.evaluations} candidates, {scorer.api_calls} successful HTTP calls, "
              f"{scorer.input_tokens:,} reported input tokens.")
        print(f"Approximate API cost at $0.042/M input tokens: "
              f"${scorer.input_tokens * 0.042 / 1_000_000:.6f}")


if __name__ == "__main__":
    main()
