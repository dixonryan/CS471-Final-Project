#!/usr/bin/env python3
"""
hmm_learning.py -- how the HMM learns its two parameters, SIGMA and P_KEEP.
Plain Python, no libraries.  Used by learn_params.py (training) and by
hmm_predict.py / gui.py ("keep learning" from each track it predicts).

SIGMA (sensor noise) -- learned by measuring report errors
  With training data:  compare each report to the TRUE position at that time.
      SIGMA = square root of the average squared error (per axis).
  Without (keep learning):  if the object moves smoothly, a report should sit
      on the straight line between the report before it and the report after
      it.  How far reports land off that line shows the noise.  (The line
      itself is built from two noisy reports, so the miss is a bit bigger than
      the noise alone; dividing by (1 + w1^2 + w2^2) corrects for that.)

P_KEEP (chance of keeping direction) -- learned with gradient descent
  Like tuning a dial:
    1. Hide the last HOLDOUT reports of a track.
    2. Run the HMM on the rest with P_KEEP a little higher (+NUDGE) and a
       little lower (-NUDGE), and predict where the object will be at the
       hidden times.
    3. Measure each version's error: distance from the true position
       (training) or from the hidden reports themselves (keep learning).
    4. slope = (error_higher - error_lower) / (2 * NUDGE)
       P_KEEP = P_KEEP - LEARNING_RATE * slope
       i.e. move toward whichever side had less error.  A bigger slope (a
       clearer difference) means a bigger step; the learning rate scales it.
       One odd track can give a huge slope, so a single step is capped at
       MAX_STEP ("gradient clipping").

WHY P_KEEP ISN'T JUST COUNTED
  Counting true box-to-box moves gives P_KEEP of about 0.2, because a
  diagonal path on a 6-direction grid alternates +x, +y, +x, ...  But this
  model represents a diagonal as a MIX of directions that each keep going, so
  it predicts best with a high P_KEEP.  Learning P_KEEP from prediction error
  finds the value that works best for this model.
"""

import json       # saves / loads what was learned
import math       # sqrt
import os         # checks whether a saved file exists

import hmm_predict as hmm   # runs the HMM while learning

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
HOLDOUT = 5            # reports hidden at the end of a track to check predictions against
NUDGE = 0.02           # how far above / below the current P_KEEP to test
P_KEEP_MIN = 0.50      # P_KEEP is kept between these values (the +/- NUDGE test
P_KEEP_MAX = 0.97      #   values must stay below 1.0, or the object could never turn)
MAX_STEP = 0.05        # "gradient clipping": P_KEEP never moves more than this in one step
TRAINED_FILE = os.path.join("model", "trained_params.json")    # the trained model: written by learn_params.py,
                                        #   and updated by "keep learning"


# ---------------------------------------------------------------------------
# SIGMA
# ---------------------------------------------------------------------------
def sigma_terms_from_truth(times, reports, truth_times, truth_points):
    """Squared report errors against the true path.
    Returns (sum of squared errors, how many numbers were added up)."""
    total, count = 0.0, 0
    for t, report in zip(times, reports):
        true_p = true_position_at(truth_times, truth_points, t)
        for axis in range(3):
            total += (report[axis] - true_p[axis]) ** 2
            count += 1
    return total, count


def sigma_terms_from_reports(times, reports):
    """Squared misses of each report from the line between its neighbors,
    corrected for the noise in the neighbors themselves.
    Returns (sum, how many numbers were added up)."""
    total, count = 0.0, 0
    for i in range(1, len(times) - 1):
        span = times[i + 1] - times[i - 1]
        if span <= 0:
            continue
        w2 = (times[i] - times[i - 1]) / span     # how far report i is from i-1 to i+1 (0..1)
        w1 = 1 - w2
        for axis in range(3):
            on_line = w1 * reports[i - 1][axis] + w2 * reports[i + 1][axis]
            total += (reports[i][axis] - on_line) ** 2 / (1 + w1 ** 2 + w2 ** 2)
            count += 1
    return total, count


def true_position_at(times, points, t):
    """Position on a saved path at time t (straight line between saved points)."""
    for i in range(1, len(times)):
        if times[i] >= t:
            t0, t1 = times[i - 1], times[i]
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return tuple(points[i - 1][k] + f * (points[i][k] - points[i - 1][k]) for k in range(3))
    return points[-1]


# ---------------------------------------------------------------------------
# P_KEEP
# ---------------------------------------------------------------------------
def holdout_error(times, reports, target_points, sigma, p_keep, box_size=1.0):
    """Hide the last HOLDOUT reports, run the HMM on the rest with these
    parameters, predict where the object is at each hidden report's time,
    and return the average distance to `target_points` (one per hidden report:
    the true positions when training, or the hidden reports when keep learning)."""
    hmm.set_params(sigma, p_keep, box_size)
    early_t, early_r = times[:-HOLDOUT], reports[:-HOLDOUT]
    hidden_t = times[-HOLDOUT:]
    speed = hmm.estimate_speed(early_t, early_r)
    B = hmm.run_filter(early_t, early_r, speed)
    # predict forward one hidden report at a time (each continues from the last)
    total, t_done = 0.0, early_t[-1]
    for t, target in zip(hidden_t, target_points):
        B = hmm.predict(B, speed, t - t_done)
        t_done = t
        total += distance(hmm.summarize(B)["mean"], target)
    return total / HOLDOUT


def distance(a, b):
    """Straight-line distance between two (x, y, z) points."""
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def gradient_step(p_keep, error_higher, error_lower, learning_rate):
    """One gradient descent step: move P_KEEP toward the side with less error."""
    slope = (error_higher - error_lower) / (2 * NUDGE)
    step = -learning_rate * slope
    step = max(-MAX_STEP, min(MAX_STEP, step))          # gradient clipping
    new_p = p_keep + step
    return min(P_KEEP_MAX, max(P_KEEP_MIN, new_p))     # keep it in range


def can_learn_p_keep(times):
    """Need enough reports left after hiding HOLDOUT of them."""
    return len(times) >= HOLDOUT + 5


# ---------------------------------------------------------------------------
# Keep learning (used when "trained" is picked and keep learning is on)
# ---------------------------------------------------------------------------
def load_model(start_sigma, start_p_keep):
    """The trained model from trained_params.json.  If there isn't one yet
    (learn_params.py never ran), a new model that starts from the given
    (hand-set) values -- keep learning can then build it up from scratch."""
    model = load_json(TRAINED_FILE)
    if model is None:
        model = {"sigma": start_sigma, "p_keep": start_p_keep, "tracks": 0,
                 "sigma_sum": 0.0, "sigma_count": 0}
    model.setdefault("learned_after_training", 0)   # tracks learned from since training
    model.setdefault("learning_history", [])
    return model


def keep_learning(times, reports, model, learning_rate):
    """Learn a little from one track (its reports only -- no answer key) and
    return the updated model.
      SIGMA:  add this track's report misses to the model's running totals.
              The training data is already in those totals, so one new track
              only nudges SIGMA a little.
      P_KEEP: one gradient descent step, checked against the track's own last
              HOLDOUT reports (hide them, predict them, see which way is better)."""
    # SIGMA: add to the running totals
    total, count = sigma_terms_from_reports(times, reports)
    model["sigma_sum"] += total
    model["sigma_count"] += count
    if model["sigma_count"] > 0 and model["sigma_sum"] > 0:     # (perfectly clean data would give 0)
        model["sigma"] = math.sqrt(model["sigma_sum"] / model["sigma_count"])

    # P_KEEP: one gradient step using this track's hidden reports as the check
    p = model["p_keep"]
    if can_learn_p_keep(times):
        hidden_reports = reports[-HOLDOUT:]
        box = model.get("box_size", 1.0)
        err_higher = holdout_error(times, reports, hidden_reports, model["sigma"], p + NUDGE, box)
        err_lower = holdout_error(times, reports, hidden_reports, model["sigma"], p - NUDGE, box)
        model["p_keep"] = gradient_step(p, err_higher, err_lower, learning_rate)

    model["learned_after_training"] = model.get("learned_after_training", 0) + 1
    model.setdefault("learning_history", []).append(
        {"tracks": model["learned_after_training"], "sigma": model["sigma"], "p_keep": model["p_keep"]})
    return model


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------
def load_json(path):
    """Read a saved JSON file, or None if it doesn't exist yet."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def save_json(path, data):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)       # e.g. make model/ the first time
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
