#!/usr/bin/env python3
"""
analyze_failures.py -- WHY does the HMM lose to "stays put" on some tracks?

HOW TO RUN (no arguments; needs the test tracks and trained_params.json):
    python analyze_failures.py

For each of the 50 test tracks, 10 s ahead, it measures:
  lose          did the HMM have more error than "stays put"?
  dir_error     angle between the direction the HMM predicted the object would
                move and the direction it really moved (0 = perfect)
  moved_ratio   how far the HMM's prediction moved / how far the object moved
                (1 = right distance, below 1 = too short)
  p_stopped     the HMM's belief that the object has STOPPED at the last report
  turn          how much the object turned after its last report, compared with
                the direction of its last few reports
  axis_share    how much of the object's motion was along one axis
                (100% = straight along x, y or z; 33% = perfectly diagonal)

It also checks the +/- uncertainty at 2, 5 and 10 s: on how many tracks did the
true position land inside the +/- circle, and inside twice the circle?

Writes results/failure_analysis.csv, results/uncertainty_check.csv and
results/failure_analysis.png and prints a summary.  Takes about a minute (uses every processor core).
"""

import csv
import math
import os
from multiprocessing import Pool

import evaluate
import hmm_learning as learning
import hmm_predict as hmm

AHEAD = 10                     # seconds ahead to analyze


def unit(v):
    """Scale a vector to length 1."""
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def angle(a, b):
    """Angle between two directions, in degrees."""
    c = sum(x * y for x, y in zip(unit(a), unit(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def analyze(track):
    """All the measurements for one track (runs in a worker process)."""
    name, times, reports, key = track
    trained = learning.load_json(learning.TRAINED_FILE)
    hmm.set_params(trained["sigma"], trained["p_keep"], trained.get("box_size", 1.0))
    speed = hmm.estimate_speed(times, reports)
    B = hmm.run_filter(times, reports, speed)
    future = hmm.predict_future(B, speed)          # belief at 2, 5 and 10 s ahead
    prediction = hmm.summarize(future[AHEAD])["mean"]

    # uncertainty check: is the true position inside the +/- circle (and 2x it)?
    inside = {}
    for t, B_future in future.items():
        guess = hmm.summarize(B_future)                 # predicted position and its +/-
        miss = learning.distance(guess["mean"], key[t])  # how far off it really was
        inside[t] = (miss <= guess["std"], miss <= 2 * guess["std"])

    last = reports[-1]
    truth = key[AHEAD]
    predicted_move = [prediction[i] - last[i] for i in range(3)]
    true_move = [truth[i] - last[i] for i in range(3)]
    recent = [last[i] - reports[max(0, len(reports) - 6)][i] for i in range(3)]   # last ~5 reports
    after = [key[10][i] - key[2][i] for i in range(3)]                             # true motion after
    return {
        "track": name,
        "hmm_error": learning.distance(prediction, truth),
        "stays_put_error": learning.distance(last, truth),
        "dir_error": angle(predicted_move, true_move),
        "moved_ratio": learning.distance(prediction, last) / learning.distance(truth, last),
        "p_stopped": sum(p for (box, d), p in B.items() if d == "STOPPED") / sum(B.values()),
        "turn": angle(recent, after),
        "axis_share": max(abs(x) for x in after) / sum(abs(x) for x in after),
        "inside": inside,
    }


def average(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def main():
    tracks = evaluate.load_test_tracks()
    with Pool() as pool:
        rows = pool.map(analyze, tracks)
    for r in rows:
        r["lose"] = r["hmm_error"] >= r["stays_put_error"]
    losers = [r for r in rows if r["lose"]]
    winners = [r for r in rows if not r["lose"]]

    # ---- summary ----
    print(f"{len(losers)} of {len(rows)} tracks: HMM worse than 'stays put' {AHEAD} s ahead\n")
    print(f"{'track':<16}{'HMM':>7}{'stay':>7}{'dir err':>9}{'moved':>7}{'P(stop)':>9}{'turn':>7}")
    for r in losers:
        print(f"{r['track']:<16}{r['hmm_error']:7.2f}{r['stays_put_error']:7.2f}{r['dir_error']:8.0f}°"
              f"{r['moved_ratio']:7.2f}{r['p_stopped']:9.2f}{r['turn']:6.0f}°")
    print()
    for label, group in (("losers ", losers), ("winners", winners)):
        print(f"{label}: direction error {average(group, 'dir_error'):4.0f}° | moved ratio "
              f"{average(group, 'moved_ratio'):.2f} | P(stop) {average(group, 'p_stopped'):.2f} | "
              f"turn after last report {average(group, 'turn'):3.0f}°")
    good_dir = [r for r in rows if r["dir_error"] < 30]
    print(f"\ndirection within 30°: {len(good_dir)} tracks, HMM lost on {sum(r['lose'] for r in good_dir)}")
    straight = [r for r in rows if r["turn"] < 20]
    print(f"object kept going straight (turn < 20°): {len(straight)} tracks, HMM lost on "
          f"{sum(r['lose'] for r in straight)}")
    print(f"all tracks: the prediction moves {average(rows, 'moved_ratio'):.0%} as far as the object really does")

    # ---- uncertainty check: how often is the truth inside the +/- circle? ----
    print("\nUNCERTAINTY CHECK (true position inside the +/- circle)")
    check = []
    for t in hmm.PREDICT_TIMES:
        in_1x = sum(r["inside"][t][0] for r in rows)    # count tracks inside 1x the circle
        in_2x = sum(r["inside"][t][1] for r in rows)    # count tracks inside 2x the circle
        check.append((t, in_1x, in_2x))
        print(f"  {t:>2} s ahead: inside 1x on {in_1x}/{len(rows)} tracks, inside 2x on {in_2x}/{len(rows)}")

    # ---- save ----
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "failure_analysis.csv"), "w", newline="") as f:
        cols = ["track", "lose", "hmm_error", "stays_put_error", "dir_error", "moved_ratio",
                "p_stopped", "turn", "axis_share"]
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] if c in ("track", "lose") else f"{r[c]:.3f}" for c in cols])
    with open(os.path.join("results", "uncertainty_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seconds_ahead", "tracks_inside_1x", "tracks_inside_2x", "tracks"])
        for t, in_1x, in_2x in check:
            w.writerow([t, in_1x, in_2x, len(rows)])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.3))
    gain = [r["stays_put_error"] - r["hmm_error"] for r in rows]
    colors = ["#d9534f" if r["lose"] else "#2a6fdb" for r in rows]
    ax.scatter([r["dir_error"] for r in rows], gain, c=colors, s=28)
    ax.axhline(0, color="#555", lw=1)
    for r, g in zip(rows, gain):
        if r["lose"]:
            ax.annotate(r["track"][-3:], (r["dir_error"], g), textcoords="offset points",
                        xytext=(5, -10), fontsize=8, color="#d9534f")
    ax.set_xlabel("direction error of the HMM's prediction (degrees)")
    ax.set_ylabel(f"HMM advantage {AHEAD} s ahead\n(stays-put error minus HMM error)")
    ax.set_title("The HMM wins when it gets the direction right (red = loses)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join("results", "failure_analysis.png"), dpi=130)
    print("\nSaved results/failure_analysis.csv, results/uncertainty_check.csv and results/failure_analysis.png")


# Needed on Windows so worker processes don't re-run everything
if __name__ == "__main__":
    os.chdir(hmm.PROJECT_FOLDER)   # work from the project folder, wherever it was started from
    main()
