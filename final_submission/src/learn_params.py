#!/usr/bin/env python3
"""
learn_params.py -- TRAIN the HMM's parameters on the training tracks.

HOW TO RUN (no arguments; run generate_tracks.py first):
    python learn_params.py

What it does (details in hmm_learning.py):
  1. SIGMA: compares every training report to the true path and averages the
     squared errors.  Shows the estimate after each track.
  2. P_KEEP: gradient descent.  Starting from START_P_KEEP, it goes through the
     training tracks BATCH_SIZE at a time (EPOCHS times over).  For each batch
     it tries P_KEEP a little higher and a little lower, checks which predicts
     the hidden part of each track better (against the TRUE path), and steps
     toward the better side by learning rate x slope.  The learning rate
     shrinks as training goes on (decay), so P_KEEP settles down instead of
     bouncing around the best value.
  3. Saves the result to trained_params.json (used when PARAM_SOURCE = "trained")
     and draws the learning curves to results/training_curves.png.
     Retraining also undoes anything "keep learning" added since.

Takes a few minutes.  It uses all of the computer's processor cores to test
several tracks at the same time.
"""

import glob                      # finds the training files
import math                      # sqrt
import os                        # file paths, makes the results folder
from multiprocessing import Pool  # runs several tracks at once (faster)

import hmm_predict as hmm
import hmm_learning as learning

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
TRAIN_FOLDER = os.path.join("data", "train")
BATCH_SIZE = 5            # tracks per gradient descent step
EPOCHS = 2                # passes through all the training tracks
LEARNING_RATE = 0.01      # how big each P_KEEP step is (x the slope) at the start
DECAY_STEPS = 10          # learning rate decay: after this many steps the
                          #   learning rate is half, after 2x as many a third, ...
START_P_KEEP = 0.60       # deliberately rough starting guess, so the learning is visible
RESULTS_FOLDER = "results"


def load_training_tracks():
    """Every training track with its true path:
    list of (times, reports, truth_times, truth_points)."""
    tracks = []
    for truth_file in sorted(glob.glob(os.path.join(TRAIN_FOLDER, "*_truth.csv"))):
        times, reports = hmm.read_track(truth_file.replace("_truth.csv", ".csv"))
        truth_times, truth_points = hmm.read_track(truth_file)
        tracks.append((times, reports, truth_times, truth_points))
    return tracks


def track_error(job):
    """Holdout error for one track with one P_KEEP (runs inside a worker process)."""
    (times, reports, truth_times, truth_points), sigma, p_keep, box_size = job
    # targets = the TRUE positions at the hidden reports' times
    hidden_t = times[-learning.HOLDOUT:]
    targets = [learning.true_position_at(truth_times, truth_points, t) for t in hidden_t]
    return learning.holdout_error(times, reports, targets, sigma, p_keep, box_size)


def learn_sigma(tracks):
    """SIGMA from report errors against the truth.  Returns (sigma, history,
    total, count) where history is the estimate after each track, and total /
    count are the running totals (saved so "keep learning" can add to them)."""
    total, count, history = 0.0, 0, []
    for n, (times, reports, truth_times, truth_points) in enumerate(tracks, start=1):
        t, c = learning.sigma_terms_from_truth(times, reports, truth_times, truth_points)
        total += t
        count += c
        history.append({"tracks": n, "sigma": math.sqrt(total / count)})
    return math.sqrt(total / count), history, total, count


def learn_p_keep(tracks, sigma, box_size, pool):
    """P_KEEP by gradient descent, BATCH_SIZE tracks per step.
    Returns (p_keep, history) where history has P_KEEP and the error at each step."""
    p = START_P_KEEP
    history = [{"step": 0, "p_keep": p, "error": None}]
    usable = [tr for tr in tracks if learning.can_learn_p_keep(tr[0])]
    # the batches for every epoch, one after another
    batches = [usable[i:i + BATCH_SIZE] for i in range(0, len(usable), BATCH_SIZE)] * EPOCHS
    for step, batch in enumerate(batches, start=1):
        rate = LEARNING_RATE / (1 + (step - 1) / DECAY_STEPS)     # learning rate decay
        # error of every track in the batch, a little higher and a little lower
        jobs = [(tr, sigma, p + learning.NUDGE, box_size) for tr in batch] + \
               [(tr, sigma, p - learning.NUDGE, box_size) for tr in batch]
        errors = pool.map(track_error, jobs)
        err_higher = sum(errors[:len(batch)]) / len(batch)
        err_lower = sum(errors[len(batch):]) / len(batch)
        p = learning.gradient_step(p, err_higher, err_lower, rate)
        error_now = (err_higher + err_lower) / 2      # error around the old P_KEEP
        history.append({"step": step, "p_keep": p, "error": error_now, "rate": rate})
        print(f"  step {step:2d}: P_KEEP {p:.3f}   prediction error {error_now:.2f}   "
              f"learning rate {rate:.4f}", flush=True)
    return p, history


def draw_curves(sigma_hist, p_hist, path):
    """Learning curves: SIGMA vs tracks, P_KEEP vs step, error vs step."""
    import matplotlib
    matplotlib.use("Agg")                       # draw to a file, no window
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ax.plot([h["tracks"] for h in sigma_hist], [h["sigma"] for h in sigma_hist], color="#2a6fdb")
    ax.set_title("Sensor noise (sigma)")
    ax.set_xlabel("training tracks used")
    ax.set_ylabel("learned sigma")

    ax = axes[1]
    ax.plot([h["step"] for h in p_hist], [h["p_keep"] for h in p_hist], marker="o", ms=3, color="#2a6fdb")
    ax.set_title("P_KEEP (gradient descent)")
    ax.set_xlabel(f"step ({BATCH_SIZE} tracks each)")
    ax.set_ylabel("learned P_KEEP")

    ax = axes[2]
    # Each batch holds different tracks (some are harder than others), so the
    # fair comparison is the SAME batch on each pass through the data.
    per_pass = len(p_hist[1:]) // EPOCHS                  # steps in one pass
    colors = ["#f0a3a1", "#d9534f", "#8b1e1b", "#4a0f0e"]
    for e in range(EPOCHS):
        part = p_hist[1 + e * per_pass: 1 + (e + 1) * per_pass]
        errs = [h["error"] for h in part]
        mean_err = sum(errs) / len(errs)
        ax.plot(range(1, len(errs) + 1), errs, marker="o", ms=3, color=colors[e % len(colors)],
                label=f"pass {e + 1} (average {mean_err:.2f})")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Prediction error on each batch")
    ax.set_xlabel("batch (same tracks on each pass)")
    ax.set_ylabel("avg distance from truth")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    tracks = load_training_tracks()
    if not tracks:
        print(f"No training tracks in {TRAIN_FOLDER}/. Run generate_tracks.py first.")
        return
    print(f"Training on {len(tracks)} tracks\n")

    print("1) Learning SIGMA from report errors...")
    sigma, sigma_hist, sigma_sum, sigma_count = learn_sigma(tracks)
    print(f"   sigma = {sigma:.3f}\n")
    # BOX SIZE: the power of ten closest to SIGMA, so the boxes are about as big as
    # the sensor noise (sigma 0.7 -> 1.0;  data in km with sigma 0.007 -> 0.01)
    box_size = 10 ** round(math.log10(sigma))
    print(f"   box size = {box_size:g}\n")

    print(f"2) Learning P_KEEP by gradient descent (start {START_P_KEEP}, learning rate "
          f"{LEARNING_RATE} with decay, {BATCH_SIZE} tracks per step, {EPOCHS} epochs)...")
    with Pool() as pool:                          # one worker per processor core
        p_keep, p_hist = learn_p_keep(tracks, sigma, box_size, pool)
    print(f"   P_KEEP = {p_keep:.3f}\n")

    learning.save_json(learning.TRAINED_FILE, {
        "sigma": sigma, "p_keep": p_keep, "box_size": box_size, "tracks": len(tracks),
        "sigma_sum": sigma_sum, "sigma_count": sigma_count,      # running totals for keep learning
        "learned_after_training": 0, "learning_history": [],    # filled in by keep learning
        "learning_rate": LEARNING_RATE, "decay_steps": DECAY_STEPS, "batch_size": BATCH_SIZE,
        "epochs": EPOCHS, "start_p_keep": START_P_KEEP,
        "sigma_history": sigma_hist, "p_keep_history": p_hist})
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    curves = os.path.join(RESULTS_FOLDER, "training_curves.png")
    draw_curves(sigma_hist, p_hist, curves)
    print(f"Saved {learning.TRAINED_FILE} and {curves}")


# Needed on Windows so worker processes don't re-run the training
if __name__ == "__main__":
    os.chdir(hmm.PROJECT_FOLDER)   # work from the project folder, wherever it was started from
    main()
