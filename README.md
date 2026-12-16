# seamless

Reassembles shuffled image puzzles using global layout search, pixel-edge matching and the Jev vision model.

**Goal:** take a photo, cut it into a 4×4 grid of 16 pieces, shuffle them, and put the image back together, using Jev (TypeSafe's image decision model) to judge which pieces belong next to each other.

**Scope:** 16 pieces only. Pieces are never rotated. Bigger puzzles come after this works reliably.

---

## Contents

1. [Version 1: merging in rounds](#1-version-1-merging-in-rounds)
2. [Version 1.1: maximin matching](#2-version-11-maximin-matching)
3. [Why rounds fail: simulation](#3-why-rounds-fail-simulation)
4. [First real Jev runs](#4-first-real-jev-runs)
5. [Success criteria](#5-success-criteria)
6. [Version 2: whole-grid search](#6-version-2-whole-grid-search)
7. [Offline comparison](#7-offline-comparison)
8. [Version 2 on the real image](#8-version-2-on-the-real-image)
9. [Step-by-step visualization](#9-step-by-step-visualization)
10. [Harder pieces: does Jev help?](#10-harder-pieces-does-jev-help)
11. [Measuring Jev's real accuracy](#11-measuring-jevs-real-accuracy)
12. [Conclusions](#12-conclusions)

---

## 1. Version 1: merging in rounds

**File:** `jev_puzzle_solver.py` (the first draft was generated with ChatGPT).

The idea was to build the image bottom-up in rounds: 16 groups → 8 → 4 → 2 → 1.

1. Cut the image into a 4×4 grid and shuffle the pieces.
2. In each round, take every ordered pair of groups and glue them side by side (H) or top to bottom (V).
3. Send each glued picture to Jev as an independent yes/no ("noul") question: *are these two adjacent in exactly this placement?* Jev's probability becomes the pair's score.
4. Choose the axis and the perfect matching (every group paired exactly once) with the highest product of scores. This is computed exactly with a bitmask dynamic program.
5. Glue the chosen pairs permanently and go to the next round.

**Cost:** about 606 Jev questions per puzzle. Round 1 alone is 240 per axis.

**Problem I saw:** with 4 vertical strips left, Jev correctly matched strips 2 + 3. But because every group must be paired, the schedule then forced 1 + 4 together (score 0.42) even though it was clearly wrong. The right answer was 1 + 2 and 3 + 4.

---

## 2. Version 1.1: maximin matching

**File:** `jev_puzzle_solver1.py`

**Change:** instead of maximizing the product of scores, pick the matching whose *weakest* join is strongest. Ties are broken by the second-weakest join, then the third, and so on (lexicographic maximin).

**Reasoning:** the product rule was happy to accept one confident join plus one bad one. Maximin avoids a very weak link whenever another option exists.

**Implementation:** the same bitmask DP, comparing sorted score tuples instead of sums. This stays exact, because adding the same score to two sorted tuples doesn't change which one is larger. I also added `evaluate_solution`, which counts how many pieces ended up in the correct cell.

**Result:** fixed that specific 1 + 4 case, but still failed on other images.

---

## 3. Why rounds fail: simulation

To understand the failures without spending money, I ran the solver offline with a **simulated Jev**:

- True seams score high, except for a "weak" fraction that score low.
- Wrong seams score low, except for an "ambiguous" fraction that look plausible.

Results on 20 shuffles of one test photo, compared with a search over complete 4×4 layouts using the *same* scores:

| Noise (ambiguous / weak) | Product rule (v1) | Maximin (v1.1) | Whole-grid search |
|---|---|---|---|
| 0% / 0% | — | all perfect* | — |
| 2% / 5% | — | all perfect* | — |
| 5% / 5% | 5/20 | 6/20 | **20/20** |
| 10% / 10% | 1/20 | 0/20 | **18/20** |
| 15% / 15% | — | 0/20 | **11/20** |

\* Checked on a broader quick test: 10 photos × 5 shuffles, all solved. "—" means not run.

**What I learned:**

- The round structure is the real problem. Joins are permanent, so one wrong pair in round 1 makes the correct final image impossible to reach.
- Accuracy doesn't drop gradually. It collapses once a few percent of the scores are misleading.
- Maximin and the product rule perform about the same, so the objective wasn't the issue. Maximin can even be worse: it will swap one true-but-weak join for two wrong-but-plausible ones to raise the minimum.
- The offline pixel scorer already in the script (`--mode edge`) solved 9 of 10 sample photos perfectly. The one failure was a very smooth image.

**Security note:** the API key had been hardcoded in the scripts. I rotated it, and the code now reads it only from the `TYPESAFE_API_KEY` environment variable.

---

## 4. First real Jev runs

**Image:** `snow-capped-mountains.jpeg` (740 × 416), seed 42, maximin script.

### Run 1: crash

- Crashed partway through round 1 with `ssl.SSLError: bad record mac`. The retry loop only caught `URLError` and `TimeoutError`, so this transient TLS error killed the run.
- The 240 H-axis scores had already been paid for and were lost, because nothing was saved to disk.
- The best H matching only scored **0.56–0.64**. Jev was barely separating good seams from bad ones on this snowy image.

### Run 2: complete

| Metric | Value |
|---|---|
| Correct pieces | **2 / 16** |
| Jev questions | 606 |
| Input tokens | 447,305 |
| Cost | ≈ $0.019 |

- Round 1 chose vertical merges. Only **2 of the 8 pairs** were actually adjacent (9 over 3 at 0.68, and 12 over 7 at 0.65). The 6 wrong pairs scored **0.61–0.67**, so they were indistinguishable from the right ones.
- Every later round only had wrong groups to choose from. Scores dropped to 0.21–0.54 and every merge was forced.

### Run 3: same image and seed

| Metric | Value |
|---|---|
| Correct pieces | **2 / 16** |
| Correct pairs in round 1 | 4 / 8 (2+1, 9+3, 5+4, 12+7) |
| Round 1 scores | 0.62–0.70 |
| Later rounds | 0.19–0.55, all forced |
| Cost | ≈ $0.019 (447,243 tokens) |

- **Jev's answers change between identical runs.** The same questions led to different pairs.
- Even with half of round 1 correct, the forced later rounds ruined the result.

**Conclusion:** two problems combined. The scores were too close to call on low-texture images, and the round design couldn't recover from any mistake.

---

## 5. Success criteria

Before rebuilding, I set what "working" means:

1. **16/16 on the mountain image** (seed 42) in both pixel and combined mode.
2. **≥ 90% perfect** on a test set of 5–10 different images, with several shuffle seeds each.
3. **A comparison table** of old rounds vs. pixel vs. Jev vs. combined, with accuracy, neighbour accuracy, Jev questions and cost per puzzle.

---

## 6. Version 2: whole-grid search

**File:** `jev_puzzle_solver2.py`

| # | Decision | Reason | Result |
|---|---|---|---|
| D1 | **Replace merge rounds with a beam search over full layouts.** Fill the grid row by row, keep the best 3,000 partial layouts, and score each layout as the sum of log scores of all 24 seams. | Rounds lock in early mistakes (sections 3 and 4). | Runs in ~1 s. With identical simulated scores: rounds 0/50 perfect, grid search 50/50. |
| D2 | **Better pixel scorer.** Extrapolate each edge's gradient one pixel across the seam, in both directions, and normalize against each piece's second-best candidate. | The old scorer compared raw edge rows and failed on smooth images (moon: 9/16). Normalizing rewards pairs that clearly beat the alternatives. | Clean cuts: 50/50 perfect, up from 45/50. |
| D3 | **Ask Jev only about each piece's top-4 pixel candidates per direction** ("combined" mode). | Fewer questions means lower cost and faster runs. | ~160 questions instead of 606 (−74%). The shortlist contains the true neighbour 100% of the time on clean cuts and 92% on damaged pieces. Trying K = 6 or 8 and weights 0.3–0.7 changed little. |
| D4 | **Show Jev a zoomed seam view** (half of each piece, enlarged) instead of two whole pieces shrunk down. | The useful detail is right at the seam. | Tested in sections 8 and 10. |
| D5 | **Cache every Jev answer** in `jev_cache.json`, keyed by model, view, direction and piece content. | Crashes and reruns kept paying for the same questions. | A rerun makes 0 new calls. |
| D6 | **Retry any network error** (`OSError`, which includes SSL errors), and send requests in parallel. | Run 1 crashed on a transient SSL error. | The self-test injects an SSL error, and the run recovers. |
| D7 | **Optional `--final-check`:** Jev judges the top 5 complete images. | Judging a whole picture might be Jev's strength. | Built, off by default, not yet tested with real Jev. |
| D8 | **Run logging:** each run writes `summary.json` and appends to `runs.jsonl`. | Comparable records across experiments. | Built. |
| D9 | **Neighbour accuracy metric:** the share of adjacent pairs that were also adjacent in the original. | Position accuracy gives no credit for a correct block that is shifted one cell. | Built. |
| D10 | **API key only from the environment.** | The old key had been exposed. | Done. |

---

## 7. Offline comparison

**Setup:** 10 standard test photos (from scikit-image) × 5 shuffles = 50 puzzles per column.

- **Jev (sim)** is the simulated Jev from section 3.
- **Damaged** pieces have noise, JPEG artifacts and 2 px of worn edges, to imitate physical pieces.

Perfect puzzles out of 50 (mean correct pieces out of 16 in brackets):

| Method | Clean, noise 10% | Damaged, noise 10% | Damaged, noise 25% | Damaged, noise 40% / 30% | Jev questions |
|---|---|---|---|---|---|
| Old rounds + old pixel scorer | 45 (15.3) | 13 (5.8) | 13 (5.8) | 13 (5.8) | 0 |
| Old rounds + Jev (sim), maximin | **0 (1.8)** | 0 (3.4) | 0 (1.2) | 0 (1.0) | ~611 |
| New pixel only | **50 (16.0)** | 25 (9.6) | 25 (9.6) | 25 (9.6) | 0 |
| New Jev only (sim), all pairs | 50 (16.0) | **50 (16.0)** | 0 (1.8) | 0 (1.8) | 480 |
| New combined (sim) | 50 (16.0) | 35 (12.7) | **31 (10.8)** | **30 (10.4)** | ~162 |

**Takeaways (simulation only):**

1. The round design was the main bug. With the same scores, the grid search went from 0/50 to 50/50.
2. On clean digital cuts, the pixel scorer alone is perfect.
3. Jev-only collapses once ~25% of its answers are misleading. Combined degrades more gently.
4. *Note:* section 11 shows that the simulated Jev was more accurate than the real one.

---

## 8. Version 2 on the real image

**Image:** `snow-capped-mountains.jpeg`, seed 42, clean pieces.

| Mode | Correct pieces | Correct neighbours | Lead over runner-up* | Jev questions | Cost | Time |
|---|---|---|---|---|---|---|
| Maximin rounds (v1.1) | 2 / 16 | — | — | 606 | ≈ $0.019 | several min |
| **Pixel** | **16 / 16** | 24 / 24 | 3.02 | 0 | $0 | 0.2 s |
| **Combined** | **16 / 16** | 24 / 24 | 2.21 | 160 (82 H + 78 V) | ≈ $0.0053 | 137.6 s |

\* *Lead over runner-up* is the difference in log-score between the best and second-best layout. A lead of 3.02 means the best layout is about e³ ≈ 20× more likely than the next one.

- Combined used 126,487 input tokens, **72% cheaper** than the old script.
- Two "connection reset by peer" errors were retried automatically.
- Adding Jev slightly *lowered* the confidence lead on clean pieces (3.02 → 2.21).
- **Criterion 1 is met.**

---

## 9. Step-by-step visualization

Version 2 has no rounds, so I needed a new way to show the solving process. Every run now writes a `steps/` folder:

| File | Shows |
|---|---|
| `01_cut.png` | The image cut into a 4×4 grid |
| `02_scrambled.png` | Shuffled pieces with numbers |
| `03_candidates_right.png` | Each piece's top 3 right-hand neighbours with scores (green = confident, red = doubtful) |
| `04_candidates_below.png` | The same for neighbours below |
| `05_01` – `05_16_placing.png` | The grid filling in one piece at a time, showing the search's current best partial layout; the caption flags when the search rearranges earlier pieces |
| `06_final.png`, `06b_runner_up.png` | Final answer and second-best, with seams coloured by confidence |
| `solving.gif` | All of the above as one animation |
| `trace.json`, `pieces/` | Every step as data, so a UI can replay it without re-running the solver |

`--no-steps` turns this off. On a sample photo (cat, pixel mode) the solver got 16/16 with a lead of 4.12, and frame 6 shows the search changing its mind about earlier pieces.

---

## 10. Harder pieces: does Jev help?

Clean digital cuts are too easy for the pixel scorer, so I added `--damage 0–3`. It applies noise, JPEG artifacts, worn edges and, at level 3, blur to every piece. The damage is deterministic per seed, so cached Jev answers still match. Scoring now uses the known shuffle (`evaluate_layout`), because damaged pieces no longer match the original pixel for pixel.

| Level | Noise σ | JPEG quality | Worn edge | Blur |
|---|---|---|---|---|
| 1 | 4 | 60 | 1 px | — |
| 2 | 6 | 30 | 2 px | — |
| 3 | 10 | 20 | 3 px | 0.8 |

### Offline (10 photos × 3 seeds, simulated Jev)

| Damage | Pixel only | Combined, sim 10% | Combined, sim 25% |
|---|---|---|---|
| 0 | 30/30 | 30/30 | 30/30 |
| 1 | 27/30 | 27/30 | 27/30 |
| **2** | **15/30** (10.2) | **21/30** (13.4) | **20/30** (12.1) |
| 3 | 14/30 (9.3) | 21/30 (11.5) | 19/30 (11.3) |

I picked **level 2** for the real test, since that's where pixel-only starts failing in simulation.

### Real (mountain image, damage 2, seed 42)

| Mode | Correct pieces | Correct neighbours | Lead | Jev questions | Cost | Time |
|---|---|---|---|---|---|---|
| **Pixel** | **16 / 16** | 24 / 24 | 0.14 | 0 | $0 | 1.0 s |
| Combined | 13 / 16 | 19 / 24 | 0.07 | 156 | ≈ $0.0052 | 194 s |

- Combined got the **three top-left sky pieces** wrong.
- **The real result went the opposite way from the simulation.**
- The combined run hit several network errors (reset, SSL, write timeout). Requests used to be able to hang for a long time, because `urlopen`'s timeout only limits each socket read, not the whole request. I added a hard 180 s deadline per request and cut parallel requests from 4 to 2. `--workers 1` is available if resets continue.

---

## 11. Measuring Jev's real accuracy

Using the `trace.json` files from both damage-2 runs, I measured Jev directly against the true layout. No new API calls were needed. All 24 true seams were in the shortlist, so the shortlist wasn't the problem.

**AUC** below is the chance that a random true seam scores higher than a random wrong one: 0.5 is a coin flip, 1.0 is perfect.

| | Jev AUC | Pixel AUC | Jev mean (true / wrong) | Jev picks correct best partner | Pixel picks correct best partner |
|---|---|---|---|---|---|
| Left-right seams | 0.89 | **0.96** | 0.50 / 0.31 | 10 / 12 | **11 / 12** |
| Top-bottom seams | 0.74 | **0.90** | 0.45 / 0.36 | 7 / 12 | **8 / 12** |

**The sky error.** The true top row is 14 → 8 → 9 → 15.

| Seam | Jev score | Pixel score | Jev's top choice for the left piece |
|---|---|---|---|
| 14 → 8 (true) | 0.46 | 0.37 | **14 → 15 at 0.58** (wrong) |
| 8 → 9 (true) | 0.66 | 0.73 | 8 → 9 ✓ |
| 9 → 15 (true) | 0.52 | 0.37 | **9 → 14 at 0.54** (wrong) |

Two small mistakes on featureless sky were enough to reorder the four sky pieces.

**Re-weighting the same answers:**

| Jev weight | 0 (pixel only) | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 1.0 (Jev only) |
|---|---|---|---|---|---|---|---|
| Correct pieces | 16 | 16 | 16 | 16 | 13 | 13 | 13 |

**Decision D11:** lower the default Jev weight from 0.5 to **0.2**. This is based on one image, so it's provisional.

---

## 12. Conclusions

1. **The original failure was the algorithm, not the model.** Merging in rounds locked in early mistakes (2/16). A whole-grid search fixed it: 16/16 on the mountain image with pixels, with pixels + Jev, and with damaged pieces (pixel mode).
2. **For digitally cut pieces, simple pixel continuity beats Jev.** It's free and takes about 1 s, compared with about $0.005 and about 3 minutes.
3. **Jev does understand seams, but it's less precise.** It reached an AUC of 0.74–0.89 from images alone, but on featureless regions like sky its small errors add up.
4. **Simulations can mislead.** My simulated Jev was more accurate than the real one. Measuring real answers from the saved traces gave the honest picture.
5. **Cost:** the final pipeline needs about 160 Jev questions per puzzle instead of 606, and with caching, reruns are free.

**Status:** the solver phase is complete. Next is the UI: upload an image, choose N, animate the cut and the scramble, then replay the solve from `trace.json`.
