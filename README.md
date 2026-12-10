# HMM Location Predictor — CS471 Final Project

C1C Ryan and C1C Castellanos; README written by Claude

**Double-click `Start HMM Predictor.pyw` to run everything.** A Hidden Markov Model that estimates a moving object's true position from noisy, irregularly timed 3D location reports (for example, sonar contacts on a submarine) and predicts where it will be 2, 5 and 10 seconds later. The model **learns** its two parameters, the sensor noise (σ) and how likely the object is to keep its heading (P_KEEP), either from training data or on its own as it sees more tracks.

On 50 test tracks it never trained on, the trained HMM has **30% less error than "assume it stays put"** 10 seconds ahead, and is closer on 43 of 50 tracks.

---

## Setup and use (no terminal needed)

1. Install **Python 3.8 or newer** from python.org (on Windows, tick "Add Python to PATH").
2. Download this repository (green **Code** button → **Download ZIP**, then unzip it, or `git clone` it). In the project folder, double-click **`Start HMM Predictor.pyw`**. The first time, it offers to install matplotlib (the plotting library) with one click.

   **Dependencies:** Python 3.8+ and matplotlib 3.6+ (listed in `requirements.txt`; install with `pip install -r requirements.txt`). Everything else is the Python standard library (tkinter, csv, math, multiprocessing).
3. Everything is a button in the window. It has two halves: **Predict** (use the model) and **Train** (train and evaluate it), which holds the Train and Results tabs. Results is grayed out until a trained model exists and while training runs. A separate **Code tests** tab on the far right checks the code (for programmers), not how good the model is.

| Tab → button | Same as running | What it does | Time* |
|---|---|---|---|
| **Predict** → Run prediction | `python src/hmm_predict.py data/test_track.csv` | Open a CSV, pick hand-set or trained parameters (optionally "keep learning from each track", learning rate adjustable), see the estimated path and predictions with uncertainty | seconds |
| **Train** → Make test and training data | `python src/generate_tracks.py` | Sample track, 50 test tracks + answer keys, 100 training tracks | seconds |
| **Train** → Train model | `python src/learn_params.py` | Trains σ and P_KEEP (the graph updates live); saves `model/trained_params.json` and `results/training_curves.png` | ~7 min |
| **Code tests** (far right) → Run code tests | `python src/test_code.py` | 24 unit tests: does the code do what it should? | ~25 s |
| **Results** → Evaluate model | `python src/evaluate.py` | Trained HMM vs. untrained HMM, straight line and stays put; table + graph, plus the counting result | ~2–5 min |
| **Results** → Analyze failures | `python src/analyze_failures.py` | Why the HMM loses on some tracks (direction error, stop belief, turns), and how often the truth lands inside the ± circle | ~1 min |

\*Measured on a 2-core machine; more cores = faster.

Long jobs show their progress live and can be stopped. Every script also runs from a terminal, as listed above (from the project folder), with no options; settings are constants at the top of each file. Paths are always relative to the project folder, which each script finds from its own location, so the project works wherever it's downloaded.

**Reproducible:** every random number comes from a fixed seed, so these produce **the same files and the same numbers every time**. The data, the trained model (`model/trained_params.json`: σ 0.700, P_KEEP 0.930) and `results/` are all included, so everything works right away. To reproduce the training yourself, click **Train → Train model** (about 7 minutes, or `python src/learn_params.py`) with the default settings; you'll get exactly the same model and, after **Evaluate model**, the same results.

**Your own data:** a CSV whose first line is `t,x,y,z`, then one row per report. `t` is in seconds (gaps can be uneven); x, y, z can be in any unit as long as all three use the same one.

## Files

```
CS471-Final-Project/
├── Start HMM Predictor.pyw   double-click to open the program (installs matplotlib if needed)
├── README.md                 this file
├── requirements.txt          dependencies (matplotlib 3.6+)
├── Documentation_Statement.pdf   who did what, and the help we received
├── src/                      the code
├── data/                     the tracks (made by src/generate_tracks.py)
├── model/                    the trained model (made by src/learn_params.py)
├── results/                  tables and graphs
├── docs/                     the report and the guides
└── ARCHIVE_L36_CHECKPOINT/   old: the Lesson 36 checkpoint, its README, and the course guide
```

| File | Purpose |
|---|---|
| `src/hmm_predict.py` | The HMM: forward algorithm (predict + update), prediction, settings |
| `src/hmm_learning.py` | How σ and P_KEEP are learned (training and keep learning) |
| `src/learn_params.py` | Trains on `data/train/` and saves `model/trained_params.json` |
| `src/gui.py` | The window: a Predict half (3D or 2D plots), a Train half (Train and Results tabs), and a Code tests tab |
| `src/generate_tracks.py` | Makes synthetic tracks with known true paths |
| `src/evaluate.py` | Scores the HMM against the baselines and makes the graph |
| `src/analyze_failures.py` | Failure analysis of the tracks where the HMM loses |
| `src/test_code.py` | Code tests (24): checks the code, not the model |
| `data/test_track.csv`, `data/test_track_key.csv` | Sample track and its answer key |
| `data/demo_track.csv` | Hand-made demo: east, north, up, stops, then west (predictions should head west) |
| `data/demo_learning_track.csv` | Demo for Keep learning: very noisy (σ 2.0) and turns every 1–3 s. One run moves σ 0.70 → 0.91 and P_KEEP 0.93 → 0.88. Retrain afterwards to undo. |
| `data/tests/`, `data/test_keys/` | 50 test tracks and their answer keys (never used for training) |
| `data/train/` | 100 training tracks with their full true paths |
| `model/trained_params.json` | The trained model: σ, P_KEEP and box size (set from σ), plus the training history |
| `results/` | Tables and graphs from training, evaluation and failure analysis |
| `docs/HMM_Final_Report.pdf` | Final report (5 pages) |
| `docs/HMM_Predictor_Tutorial.pdf`, `docs/HMM_Predictor_Documentation.pdf` | How to use it, and the full reference |
| `Documentation_Statement.pdf` | Documentation statement: who did what, and the help we received |
| `docs/PROJECT_OVERVIEW.txt` | Project summary and detailed notes |
| `ARCHIVE_L36_CHECKPOINT/` | **Old, for reference only:** the Lesson 36 checkpoint (terminal-only predictor, its test tracks and predictions), its original README, and the course's project guide. Nothing in the final project uses it. |

## How it works

**The HMM** (CS471 Lesson 23):
- **Hidden state** = (grid box, direction). Direction is one of +x, −x, +y, −y, +z, −z, or STOPPED. The grid has no edges, so the object can go anywhere.
- **Evidence** = a noisy location report.
- **Transition model:** for each box traveled, keep direction with P_KEEP. The rest goes to 90° turns, reversing and stopping.
- **Emission model:** a report is more likely the closer it is to the box (Gaussian, width σ).

Each report runs the **forward algorithm**:
- **Predict:** B̄(Xₜ) = Σ P(Xₜ | xₜ₋₁) B(xₜ₋₁). The object moves speed × Δt boxes, so uneven gaps work.
- **Update:** B(Xₜ) = α P(eₜ | Xₜ) B̄(Xₜ).

**Predicting the future** = keep applying Predict with no Update. The prediction is the probability-weighted average position, and the ± is its standard deviation.

**Learning:**
- **σ is measured.**
  - *Training:* compare each report to the true path.
  - *Keep learning (no truth):* if the object moves smoothly, each report should sit on the line between its neighbors, so how far reports miss that line reveals the noise.
- **P_KEEP is learned by gradient descent.** Hide the last 5 reports of a track and predict them with P_KEEP slightly higher and slightly lower. Then step toward the side with less error:
  `P_KEEP ← P_KEEP − learning_rate × slope`
  - *Training:* batches of 5 tracks, 2 passes, learning rate decay, steps capped at 0.05.
  - *Keep learning:* with the trained model selected and "Keep learning from each track" ticked, each CSV you run adds one step (P_KEEP) and its report misses (σ) to the trained model, checked against the track's own hidden reports — no answer key needed. It's saved into `model/trained_params.json`; retraining starts it over.
- **Why not just count moves?** Counting the true box-to-box moves gives P_KEEP ≈ 0.19, because diagonal paths alternate directions on a 6-direction grid. This model represents a diagonal as a *mix* of directions that each keep going, so it predicts much better with a high P_KEEP. `evaluate.py` shows the counted value is worse than doing nothing.

Settings (where parameters come from, learning rate, box size, prediction times) are constants at the top of `src/hmm_predict.py`; the GUI can change them too, plus the training settings.

## Results (50 test tracks, error = distance from the true position)

| Method | 2 s ahead | 5 s ahead | 10 s ahead |
|---|---|---|---|
| **HMM (trained)** | **1.91 ± 0.91** | **3.28 ± 1.59** | **6.04 ± 2.53** |
| HMM (untrained: σ 0.7, P_KEEP 0.60, where training starts) | 2.00 ± 0.74 | 4.32 ± 1.27 | 8.42 ± 2.37 |
| Straight line (baseline) | 3.22 ± 2.04 | 6.67 ± 4.56 | 12.52 ± 8.82 |
| Stays put (baseline) | 2.10 ± 0.78 | 4.53 ± 1.33 | 8.68 ± 2.43 |

Counting P_KEEP instead of training it gives 0.19 and errors of 2.47 / 4.99 / 9.15, worse than "stays put" (printed by `evaluate.py`).

The trained HMM vs. "stays put":
- **2 s ahead:** 9% less error, closer on 27/50 tracks
- **5 s ahead:** 28% less error, closer on 38/50 tracks
- **10 s ahead:** 30% less error, closer on 43/50 tracks

Graphs in `results/`:
- `training_curves.png`: σ and P_KEEP converging during training, and less error on the second pass.
- `error_vs_time.png`: all methods side by side.
- `failure_analysis.png`: the HMM loses only when it gets the direction wrong (never within 30°). The 7 losing tracks either turned after their last report, were wrongly judged "stopped", or were a misread diagonal.
- `uncertainty_check.csv`: the true position was inside the ± circle on 36, 42 and 45 of 50 tracks at 2, 5 and 10 s, and inside twice the circle on 48, 50 and 50.

## Limitations

- **Short horizons:** at 2 s the object has barely moved, so the HMM gains little over "stays put."
- **Six directions:** diagonal motion is represented as a mix of directions. On some tracks the HMM wrongly concludes the object has stopped, for example `data/test_track.csv` and the 7 test tracks where it loses at 10 s (listed by `evaluate.py`).
- **Constant speed:** one speed is estimated per track, so speeding up or slowing down isn't modeled.
- **Keep learning is noisier than training:** with no truth, P_KEEP wanders more (roughly 0.86–0.97).
- **Synthetic data:** all tracks are simulated, so real tracks would need retraining. The same goes for a different kind of object: retrain, or let it keep learning.
- **Plain Python:** easy to read, but slow. Smaller boxes or longer prediction times increase run time quickly.
