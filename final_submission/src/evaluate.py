#!/usr/bin/env python3
"""
evaluate.py -- measure how accurate the HMM is, compared with simple baselines.

HOW TO RUN (no arguments; run generate_tracks.py and learn_params.py first):
    python evaluate.py

Takes a few minutes (uses every processor core).  Writes to results/:
  results_table.csv        mean / std error and win counts for every method
  per_track_errors.csv     every track's error for every method
  error_vs_time.png        error 2, 5 and 10 s ahead: every method

THE COMPARISON (on the 50 test tracks in tests/ + test_keys/, never used in training):
  HMM (trained)     -- SIGMA and P_KEEP from learn_params.py
  HMM (untrained)   -- the SAME HMM with the values training started from
                       (SIGMA 0.7, P_KEEP 0.60): the control -- shows training
                       is what made the difference
  Straight line     -- baseline: extend the line through the last two reports
  Stays put         -- baseline: the last report ("last known position")
Every method is scored on exactly the same tracks.

Also prints the "counting" result: P_KEEP found by just counting how often the
true path kept its direction box by box, and how well that predicts.  It comes
out far too low (diagonal moves look like constant turning on a box grid),
which is why training uses gradient descent instead.

ERROR = straight-line distance between the predicted and the true position.
"""

import csv                       # reads keys, writes result tables
import glob                      # finds the test files
import math                      # sqrt, floor
import os                        # file paths
from multiprocessing import Pool  # scores several tracks at once (faster)

import hmm_learning as learning
import hmm_predict as hmm
import learn_params

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
RESULTS_FOLDER = "results"
TIMES = hmm.PREDICT_TIMES           # 2, 5, 10 s ahead


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def baseline_stays_put(times, reports, t):
    """The object is still where it was last reported."""
    return reports[-1]


def baseline_straight_line(times, reports, t):
    """Extend the line through the last two reports t seconds."""
    dt = times[-1] - times[-2]
    if dt <= 0:
        return reports[-1]
    return tuple(reports[-1][i] + (reports[-1][i] - reports[-2][i]) / dt * t for i in range(3))


# ---------------------------------------------------------------------------
# Loading the test set
# ---------------------------------------------------------------------------
def load_test_tracks():
    """[(name, times, reports, {seconds ahead: true position})] for tests/."""
    tracks = []
    for track_file in sorted(glob.glob(os.path.join("data", "tests", "*.csv"))):
        name = os.path.basename(track_file)[:-4]
        times, reports = hmm.read_track(track_file)
        key = {}
        with open(os.path.join("data", "test_keys", name + "_key.csv"), newline="") as f:
            for row in csv.DictReader(f):
                key[int(row["seconds_after_last_report"])] = (float(row["x"]), float(row["y"]), float(row["z"]))
        tracks.append((name, times, reports, key))
    return tracks


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def hmm_errors(job):
    """HMM error at each of TIMES for one track and one (SIGMA, P_KEEP).
    Runs inside a worker process.  Returns {seconds ahead: error}."""
    (name, times, reports, key), sigma, p_keep, box_size = job
    hmm.set_params(sigma, p_keep, box_size)
    speed = hmm.estimate_speed(times, reports)
    B = hmm.run_filter(times, reports, speed)
    return {t: learning.distance(hmm.summarize(B_future)["mean"], key[t])
            for t, B_future in hmm.predict_future(B, speed).items()}


def score_hmm(pool, tracks, sigma, p_keep, box_size=1.0):
    """HMM errors for every track: list of {seconds ahead: error}."""
    return pool.map(hmm_errors, [(tr, sigma, p_keep, box_size) for tr in tracks])


def score_baseline(tracks, baseline):
    """Baseline errors for every track: list of {seconds ahead: error}."""
    return [{t: learning.distance(baseline(times, reports, t), key[t]) for t in TIMES}
            for name, times, reports, key in tracks]


def mean_std(values):
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


# ---------------------------------------------------------------------------
# "Why not just count?" -- P_KEEP from counting true box-to-box moves
# ---------------------------------------------------------------------------
def counted_p_keep():
    """Walk every training track's TRUE path box by box and count how often a
    move goes the same way as the move before it.  (Gives about 0.2, because
    diagonal paths alternate directions.)"""
    keeps, moves = 0, 0
    for truth_file in sorted(glob.glob(os.path.join("data", "train", "*_truth.csv"))):
        _, points = hmm.read_track(truth_file)
        path_moves = []                              # e.g. ["+x", "+y", "+x", ...]
        prev = hmm.box_of(points[0])
        for p in points[1:]:
            box = hmm.box_of(p)
            for axis, name in enumerate("xyz"):      # a new box on any axis = one move
                if box[axis] != prev[axis]:
                    path_moves.append(("+" if box[axis] > prev[axis] else "-") + name)
            prev = box
        for a, b in zip(path_moves, path_moves[1:]):
            keeps += (a == b)
            moves += 1
    return keeps / moves


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------
def setup_plots():
    import matplotlib
    matplotlib.use("Agg")                       # draw to files, no windows
    import matplotlib.pyplot as plt
    return plt


def tidy(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def graph_error_vs_time(plt, summary, path):
    """Mean error (with std bars) 2, 5 and 10 s ahead for every method."""
    colors = {"HMM (trained)": "#2a6fdb", "HMM (untrained)": "#a9c4f0",
              "Straight line": "#999999", "Stays put": "#d9534f"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    methods = list(summary)
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        xs = [j + (i - (len(methods) - 1) / 2) * width for j in range(len(TIMES))]
        ax.bar(xs, [summary[m][t][0] for t in TIMES], width, yerr=[summary[m][t][1] for t in TIMES],
               color=colors.get(m, "#444"), label=m, capsize=3, error_kw={"alpha": 0.5})
    ax.set_xticks(range(len(TIMES)))
    ax.set_xticklabels([f"{t} s ahead" for t in TIMES])
    ax.set_ylabel("average error (distance from truth)")
    ax.set_title("Prediction error on 50 test tracks (bars = mean, lines = +/- 1 std)")
    ax.legend(frameon=False, fontsize=9)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    plt = setup_plots()
    tracks = load_test_tracks()
    if not tracks:
        print("No test tracks. Run generate_tracks.py first.")
        return
    trained = learning.load_json(learning.TRAINED_FILE)
    if trained is None:
        print(f"No {learning.TRAINED_FILE}. Run learn_params.py first.")
        return
    box = trained.get("box_size", 1.0)            # older models: 1.0
    hmm.set_params(trained["sigma"], trained["p_keep"], box)

    with Pool() as pool:                         # one worker per processor core
        # ---- 1. main comparison ------------------------------------------
        print(f"1) Scoring {len(tracks)} test tracks...")
        results = {          # (this order is the order of the table and graph)
            "HMM (trained)": score_hmm(pool, tracks, trained["sigma"], trained["p_keep"], box),
            "HMM (untrained)": score_hmm(pool, tracks, hmm.HAND_SIGMA, learn_params.START_P_KEEP),
            "Straight line": score_baseline(tracks, baseline_straight_line),
            "Stays put": score_baseline(tracks, baseline_stays_put),
        }
        summary = {m: {t: mean_std([r[t] for r in results[m]]) for t in TIMES} for m in results}

        print(f"\n   parameters: trained sigma {trained['sigma']:.3f}, P_KEEP {trained['p_keep']:.3f} | "
              f"untrained sigma {hmm.HAND_SIGMA}, P_KEEP {learn_params.START_P_KEEP}")
        print(f"\n   AVERAGE ERROR (mean +/- std) over {len(tracks)} tracks")
        print(f"   {'method':<15}" + "".join(f"{str(t) + ' s ahead':>18}" for t in TIMES))
        for m in results:
            print(f"   {m:<15}" + "".join(f"{summary[m][t][0]:>9.2f} +/- {summary[m][t][1]:<5.2f}" for t in TIMES))
        print("\n   HMM (trained) vs stays put:")
        for t in TIMES:
            wins = sum(a[t] < b[t] for a, b in zip(results["HMM (trained)"], results["Stays put"]))
            better = 100 * (1 - summary["HMM (trained)"][t][0] / summary["Stays put"][t][0])
            print(f"     {t:>2} s ahead: {better:+.1f}% less error, closer on {wins}/{len(tracks)} tracks")
        worse = [tr[0] for tr, a, b in zip(tracks, results["HMM (trained)"], results["Stays put"]) if a[10] >= b[10]]
        print(f"   tracks where it did worse 10 s ahead: {', '.join(worse) if worse else 'none'}")

        # save the tables
        with open(os.path.join(RESULTS_FOLDER, "results_table.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "seconds_ahead", "mean_error", "std_error", "tracks_closer_than_stays_put"])
            for m in results:
                for t in TIMES:
                    wins = sum(a[t] < b[t] for a, b in zip(results[m], results["Stays put"]))
                    w.writerow([m, t, f"{summary[m][t][0]:.3f}", f"{summary[m][t][1]:.3f}", wins])
        with open(os.path.join(RESULTS_FOLDER, "per_track_errors.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["track"] + [f"{m} {t}s" for m in results for t in TIMES])
            for i, tr in enumerate(tracks):
                w.writerow([tr[0]] + [f"{results[m][i][t]:.3f}" for m in results for t in TIMES])
        graph_error_vs_time(plt, summary, os.path.join(RESULTS_FOLDER, "error_vs_time.png"))

        # ---- the counting result (why training uses gradient descent) ----
        p_counted = counted_p_keep()
        counted = score_hmm(pool, tracks, trained["sigma"], p_counted, box)
        print(f"\n2) Counting how often the true paths kept their direction gives P_KEEP {p_counted:.3f}")
        print(f"   (gradient descent found {trained['p_keep']:.3f}).  Error predicting with the counted value: "
              + ", ".join(f"{t} s {mean_std([e[t] for e in counted])[0]:.2f}" for t in TIMES))
        print("   with the trained value: "
              + ", ".join(f"{t} s {summary['HMM (trained)'][t][0]:.2f}" for t in TIMES))

    print(f"\nSaved tables and graphs to {RESULTS_FOLDER}/")


# Needed on Windows so worker processes don't re-run everything
if __name__ == "__main__":
    os.chdir(hmm.PROJECT_FOLDER)   # work from the project folder, wherever it was started from
    main()
