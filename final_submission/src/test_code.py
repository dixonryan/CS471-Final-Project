#!/usr/bin/env python3
"""
test_code.py -- does the code do what it's supposed to?  (fast unit tests)

HOW TO RUN:
    python test_code.py

Each test checks one small piece against a result worked out by hand or a
rule that must always hold (like "probabilities add up to 1").  Uses Python's
built-in unittest library; takes a few seconds.  Every line should end in "ok".
"""

import math
import os
import random
import shutil
import tempfile
import unittest

import generate_tracks as gen
import hmm_learning as learning
import hmm_predict as hmm


class TransitionTable(unittest.TestCase):
    """P(next direction | current direction)."""

    def setUp(self):
        hmm.set_params(0.7, 0.9)

    def test_rows_add_up_to_one(self):
        # from every direction, the chances of all next directions add up to 1
        for p_keep in (0.5, 0.9, 0.97):
            hmm.set_params(0.7, p_keep)
            for old in hmm.DIRECTIONS:
                total = sum(hmm.direction_change_prob(old, new) for new in hmm.DIRECTIONS)
                self.assertAlmostEqual(total, 1.0, places=9, msg=f"P_KEEP {p_keep}, from {old}")

    def test_set_params_splits_left_over(self):
        # P_KEEP 0.9 leaves 0.1: each turn 0.02, reverse 0.01, stop 0.01
        self.assertAlmostEqual(hmm.P_TURN, 0.02)
        self.assertAlmostEqual(hmm.P_REVERSE, 0.01)
        self.assertAlmostEqual(hmm.P_STOP, 0.01)

    def test_lookups(self):
        self.assertEqual(hmm.direction_change_prob("+x", "+x"), hmm.P_KEEP)
        self.assertEqual(hmm.direction_change_prob("+x", "-x"), hmm.P_REVERSE)
        self.assertEqual(hmm.direction_change_prob("+x", "+y"), hmm.P_TURN)
        self.assertEqual(hmm.direction_change_prob("+x", "STOPPED"), hmm.P_STOP)
        self.assertEqual(hmm.direction_change_prob("STOPPED", "STOPPED"), hmm.P_STAY_STOPPED)


class ForwardAlgorithm(unittest.TestCase):
    """Predict and Update steps, checked against hand-worked numbers."""

    def setUp(self):
        hmm.set_params(0.7, 0.9)

    def test_predict_one_box_by_hand(self):
        # Start 100% sure: box (0,0,0) heading +x.  After one box of travel:
        #   keep  -> box (1,0,0) heading +x   with P_KEEP    = 0.90
        #   turn  -> box (0,1,0) heading +y   with P_TURN    = 0.02
        #   back  -> box (-1,0,0) heading -x  with P_REVERSE = 0.01
        #   stop  -> box (0,0,0) STOPPED      with P_STOP    = 0.01
        B = {((0, 0, 0), "+x"): 1.0}
        B_bar = hmm.predict_one_box(B)
        self.assertAlmostEqual(B_bar[((1, 0, 0), "+x")], 0.90)
        self.assertAlmostEqual(B_bar[((0, 1, 0), "+y")], 0.02)
        self.assertAlmostEqual(B_bar[((-1, 0, 0), "-x")], 0.01)
        self.assertAlmostEqual(B_bar[((0, 0, 0), "STOPPED")], 0.01)
        self.assertAlmostEqual(sum(B_bar.values()), 1.0)

    def test_fractional_step(self):
        # half a box of travel: 50% "moved one box", 50% "not yet"
        B = {((0, 0, 0), "+x"): 1.0}
        speed = 0.5 * hmm.BOX_SIZE                   # half a box per second
        B_half = hmm.predict(B, speed, 1.0)
        self.assertAlmostEqual(B_half[((0, 0, 0), "+x")], 0.5)
        self.assertAlmostEqual(B_half[((1, 0, 0), "+x")], 0.5 * 0.90)

    def test_update_by_hand(self):
        # Two states, 50/50.  The report sits exactly on box A's center and
        # 1 sigma away from box B's center (along x).
        #   P(e|A) = exp(0) = 1,  P(e|B) = exp(-1/2) = 0.6065
        #   alpha = 1 / (0.5*1 + 0.5*0.6065)
        #   B(A) = alpha * 0.5 * 1 = 0.6225,  B(B) = 0.3775
        hmm.set_params(1.0, 0.9)
        a, b = (0, 0, 0), (1, 0, 0)
        B_bar = {(a, "+x"): 0.5, (b, "+x"): 0.5}
        report = hmm.center(a)
        B = hmm.update(B_bar, report)
        p_b = math.exp(-0.5)
        self.assertAlmostEqual(B[(a, "+x")], 1 / (1 + p_b), places=6)
        self.assertAlmostEqual(B[(b, "+x")], p_b / (1 + p_b), places=6)

    def test_belief_always_adds_to_one(self):
        # After every Update the belief adds up to 1 -- minus the tiny bit
        # dropped with states under MIN_PROB (they're removed to keep it fast),
        # which should never be more than 0.1%.
        times, reports = hmm.read_track(os.path.join("data", "test_track.csv"))
        speed = hmm.estimate_speed(times, reports)
        B = hmm.update(hmm.prior(reports[0]), reports[0])
        for i in range(1, len(times)):
            B = hmm.update(hmm.predict(B, speed, times[i] - times[i - 1]), reports[i])
            self.assertAlmostEqual(sum(B.values()), 1.0, delta=0.001)

    def test_emission(self):
        hmm.set_params(1.0, 0.9)
        box = (0, 0, 0)
        self.assertAlmostEqual(hmm.emission_prob(hmm.center(box), box), 1.0)
        far = tuple(c + 1.0 for c in hmm.center(box))          # sqrt(3) sigma away
        self.assertAlmostEqual(hmm.emission_prob(far, box), math.exp(-1.5))

    def test_prior_is_uniform(self):
        B = hmm.prior((0.5, 0.5, 0.5))
        values = set(round(p, 12) for p in B.values())
        self.assertEqual(len(values), 1)                         # all equal
        self.assertAlmostEqual(sum(B.values()), 1.0)


class Behavior(unittest.TestCase):
    """End-to-end behavior on simple made-up tracks."""

    def setUp(self):
        hmm.set_params(0.3, 0.9)

    def test_follows_straight_line(self):
        # object moving +x at 1 unit/s with tiny noise -> should learn heading +x
        # and predict it about 5 units further along x after 5 s
        times = [float(i) for i in range(15)]
        reports = [(i * 1.0 + 0.5, 0.5, 0.5) for i in range(15)]
        speed = hmm.estimate_speed(times, reports)
        self.assertAlmostEqual(speed, 1.0, places=6)
        B = hmm.run_filter(times, reports, speed)
        s = hmm.summarize(B)
        self.assertEqual(s["dir"], "+x")
        self.assertGreater(s["dir_prob"], 0.5)
        future = hmm.predict_future(B, speed)
        predicted_x = hmm.summarize(future[5])["mean"][0]
        self.assertGreater(predicted_x, reports[-1][0] + 2.0)    # moved forward in x
        self.assertLess(predicted_x, reports[-1][0] + 6.0)       # but not past 5 s of travel

    def test_still_object_stays_put(self):
        # every report in the same spot -> speed 0 -> prediction stays there
        times = [float(i) for i in range(10)]
        reports = [(3.5, 3.5, 3.5)] * 10
        speed = hmm.estimate_speed(times, reports)
        self.assertEqual(speed, 0.0)
        B = hmm.run_filter(times, reports, speed)
        prediction = hmm.summarize(hmm.predict_future(B, speed)[10])["mean"]
        self.assertLess(learning.distance(prediction, (3.5, 3.5, 3.5)), 0.1)

    def test_uncertainty_grows(self):
        times, reports = hmm.read_track(os.path.join("data", "test_track.csv"))
        speed = hmm.estimate_speed(times, reports)
        future = hmm.predict_future(hmm.run_filter(times, reports, speed), speed)
        stds = [hmm.summarize(future[t])["std"] for t in sorted(future)]
        self.assertEqual(stds, sorted(stds))


class Learning(unittest.TestCase):
    """SIGMA and P_KEEP learning."""

    def test_gradient_step_direction(self):
        # error lower on the high side -> P_KEEP goes up, and vice versa
        self.assertGreater(learning.gradient_step(0.8, 1.0, 2.0, 0.01), 0.8)
        self.assertLess(learning.gradient_step(0.8, 2.0, 1.0, 0.01), 0.8)
        self.assertEqual(learning.gradient_step(0.8, 1.5, 1.5, 0.01), 0.8)   # flat -> no move

    def test_gradient_step_by_hand(self):
        # slope = (3.0 - 3.2) / (2 * 0.02) = -5  ->  step = -0.005 * -5 = +0.025
        self.assertAlmostEqual(learning.gradient_step(0.8, 3.0, 3.2, 0.005), 0.825)

    def test_clipping_and_limits(self):
        self.assertAlmostEqual(learning.gradient_step(0.8, 0.0, 100.0, 1.0), 0.8 + learning.MAX_STEP)
        self.assertEqual(learning.gradient_step(0.96, 0.0, 100.0, 1.0), learning.P_KEEP_MAX)
        self.assertEqual(learning.gradient_step(0.52, 100.0, 0.0, 1.0), learning.P_KEEP_MIN)

    def test_sigma_from_truth_by_hand(self):
        # every report is off by exactly 0.5 on each axis -> sigma = 0.5
        truth_t = [0.0, 10.0]
        truth_p = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
        times = [1.0, 2.0, 3.0]
        reports = [(1.5, 0.5, -0.5), (2.5, -0.5, 0.5), (3.5, 0.5, 0.5)]
        total, count = learning.sigma_terms_from_truth(times, reports, truth_t, truth_p)
        self.assertEqual(count, 9)
        self.assertAlmostEqual(math.sqrt(total / count), 0.5)

    def test_sigma_from_reports_finds_noise(self):
        # straight-line motion + known noise 0.7 -> estimate within 10%
        rng = random.Random(1)
        times, reports = [], []
        t = 0.0
        for _ in range(2000):
            t += rng.uniform(0.5, 3.0)
            times.append(t)
            reports.append(tuple(c + rng.gauss(0, 0.7) for c in (t, 0.5 * t, 0.0)))
        total, count = learning.sigma_terms_from_reports(times, reports)
        self.assertAlmostEqual(math.sqrt(total / count), 0.7, delta=0.07)


class KeepLearning(unittest.TestCase):
    """"Keep learning" updates the trained model and is saved between runs."""

    def setUp(self):
        self.old_dir = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        shutil.copy(os.path.join("data", "test_track.csv"), self.tmp)
        os.chdir(self.tmp)                    # starts with no trained_params.json here

    def tearDown(self):
        os.chdir(self.old_dir)
        shutil.rmtree(self.tmp)

    def test_without_a_trained_model_starts_from_hand_values(self):
        model = learning.load_model(0.7, 0.9)
        self.assertEqual((model["sigma"], model["p_keep"], model["tracks"]), (0.7, 0.9, 0))

    def test_saved_into_the_trained_model(self):
        model = learning.load_model(0.7, 0.9)
        times, reports = hmm.read_track("test_track.csv")
        model = learning.keep_learning(times, reports, model, 0.01)
        learning.save_json(learning.TRAINED_FILE, model)
        again = learning.load_model(0.7, 0.9)                 # "next run"
        self.assertEqual(again["learned_after_training"], 1)
        self.assertAlmostEqual(again["p_keep"], model["p_keep"])

    def test_one_track_only_nudges_a_trained_sigma(self):
        # a trained model built on lots of data (9000 report errors, sigma 0.7)
        model = {"sigma": 0.7, "p_keep": 0.9, "tracks": 100,
                 "sigma_sum": 0.49 * 9000, "sigma_count": 9000}
        times, reports = hmm.read_track("test_track.csv")
        model = learning.keep_learning(times, reports, model, 0.01)
        self.assertAlmostEqual(model["sigma"], 0.7, delta=0.01)   # barely moves


class BoxSize(unittest.TestCase):

    def test_set_params_changes_the_grid(self):
        hmm.set_params(0.7, 0.9, 2.0)                     # 2-wide boxes
        self.assertEqual(hmm.box_of((3.9, 0.0, -0.1)), (1, 0, -1))
        hmm.set_params(0.7, 0.9)                          # back to the normal 1.0


class FilesAndGenerator(unittest.TestCase):

    def test_read_track_sorts_by_time(self):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "t.csv")
        with open(path, "w") as f:
            f.write("t,x,y,z\n2,2,0,0\n0,0,0,0\n1,1,0,0\n")
        times, reports = hmm.read_track(path)
        shutil.rmtree(tmp)
        self.assertEqual(times, [0.0, 1.0, 2.0])
        self.assertEqual(reports[2], (2.0, 0.0, 0.0))

    def test_generator_is_reproducible(self):
        a = gen.simulate_track(random.Random(5))
        b = gen.simulate_track(random.Random(5))
        self.assertEqual(a[1], b[1])                              # same reports
        self.assertEqual([row[0] for row in a[2]], gen.KEY_TIMES)  # key at 2, 5, 10 s

    def test_key_times_match_predict_times(self):
        self.assertEqual(gen.KEY_TIMES, hmm.PREDICT_TIMES)


if __name__ == "__main__":
    os.chdir(hmm.PROJECT_FOLDER)   # work from the project folder, wherever it was started from
    unittest.main(verbosity=2)
