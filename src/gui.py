#!/usr/bin/env python3
"""
gui.py -- the whole project in one window (no terminal needed).

HOW TO RUN:
    double-click "Start HMM Predictor.pyw"      (or: python src/gui.py)

Needs matplotlib; the launcher offers to install it.  tkinter comes with Python.

TWO HALVES (+ CODE TESTS)
  Predict      USE the model: open a track CSV, choose hand-set or trained
               parameters (with an optional "keep learning from each track"),
               change the settings, and run.  Shows a 3D (or 2D) view of the
               reports, the HMM's estimated path, and the predictions with
               uncertainty rings, plus tables.
  Train        TRAIN and evaluate the model, in two tabs:
    Train      Make the test / training data, and train the model (with your own
               learning rate, batch size, epochs and starting P_KEEP).  The
               training graph updates live.
    Results    Evaluate the model against the baselines, and analyze its
               failures.  Grayed out until there is a trained model.
  Code tests   (its own spot, far right) Check that the CODE works -- for
               programmers; it says nothing about how good the model is.

The Train / Test / Results buttons run the same scripts you could type in a
terminal (generate_tracks.py, learn_params.py, test_code.py,
evaluate.py, analyze_failures.py) in the background, show what they print, and
can be stopped.  All the math is in hmm_predict.py and hmm_learning.py.
"""

import csv
import math
import os
import queue                # passes printed lines from background jobs to the window
import re                   # picks the numbers out of training's printed lines
import signal
import subprocess           # runs the other scripts (training, tests, evaluation)
import sys
import threading            # runs work in the background so the window doesn't freeze
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import matplotlib
matplotlib.use("TkAgg")      # draw matplotlib plots inside a tkinter window
# 3D mouse rotation: "turntable" style (spin left/right, tilt up/down) instead of
# newer matplotlib's "arcball", which lets the box tumble and flip upside down
if "axes3d.mouserotationstyle" in matplotlib.rcParams:
    matplotlib.rcParams["axes3d.mouserotationstyle"] = "azel"
import matplotlib.image
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 -- makes the "3d" plot type available

import hmm_learning as learning
import hmm_predict as hmm
import learn_params

APP_DIR = hmm.PROJECT_FOLDER     # the project folder (one level up from src/), wherever it was downloaded

# colors used in the plots
REPORT_COLOR = "#8a8a8a"
PATH_COLOR = "#2a6fdb"
PREDICT_COLOR = "#d9534f"
MARKERS = ["o", "s", "^", "D", "v"]   # marker shape for each prediction time
FLOOR_COLOR = "#b5b5b5"                # "shadows" on the floor of the 3D plot
START_VIEW = (25, -60)                 # 3D view to start from: (tilt, turn) in degrees


class PredictTab:
    """The Predict tab: open a track, pick the parameters, run, see the results."""

    def __init__(self, parent, root):
        self.root = root
        self.track_path = None        # the CSV that's open
        self.running = False

        # ---- left side: settings ----
        left = ttk.Frame(parent, padding=12)
        left.pack(side="left", fill="y")
        self.build_file_section(left)
        self.build_source_section(left)
        self.build_param_section(left)
        self.build_self_section(left)
        self.build_run_section(left)

        # ---- right side: plots on top, tables below ----
        right = ttk.Frame(parent, padding=(0, 12, 12, 12))
        right.pack(side="left", fill="both", expand=True)
        self.build_plots(right)
        self.build_tables(right)

        self.on_source_change()       # fill in the parameter boxes

    # -----------------------------------------------------------------------
    # Building the window
    # -----------------------------------------------------------------------
    def section(self, parent, title):
        """A labeled box to group related settings."""
        frame = ttk.LabelFrame(parent, text=title, padding=10)
        frame.pack(fill="x", pady=(0, 10))
        return frame

    def build_file_section(self, parent):
        box = self.section(parent, "Track")
        self.file_label = ttk.Label(box, text="No file open", width=30, foreground="#666")
        self.file_label.pack(anchor="w")
        ttk.Button(box, text="Open CSV...", command=self.open_file).pack(anchor="w", pady=(6, 0))

    def build_source_section(self, parent):
        box = self.section(parent, "Parameters come from")
        self.source = tk.StringVar(value="trained")
        for value, text in (("hand", "Hand-set (type your own)"),
                            ("trained", "Trained model")):
            ttk.Radiobutton(box, text=text, value=value, variable=self.source,
                            command=self.on_source_change).pack(anchor="w")
        # only for the trained model: learn a little from every track you run
        self.keep_learning = tk.BooleanVar(value=False)
        self.learn_check = ttk.Checkbutton(box, text="Keep learning from each track",
                                           variable=self.keep_learning, command=self.on_source_change)
        self.learn_check.pack(anchor="w", padx=(20, 0), pady=(2, 0))
        self.source_note = ttk.Label(box, text="", foreground="#666", wraplength=230)
        self.source_note.pack(anchor="w", pady=(6, 0))

    def build_param_section(self, parent):
        box = self.section(parent, "Model settings")
        self.sigma_var = tk.StringVar()
        self.p_keep_var = tk.StringVar()
        self.box_var = tk.StringVar(value=str(hmm.BOX_SIZE))
        self.times_var = tk.StringVar(value=", ".join(str(t) for t in hmm.PREDICT_TIMES))
        rows = (("Sensor noise (sigma)", self.sigma_var),
                ("P_KEEP", self.p_keep_var),
                ("Box size", self.box_var),
                ("Predict (seconds ahead)", self.times_var))
        self.param_entries = {}
        for r, (label, var) in enumerate(rows):
            ttk.Label(box, text=label).grid(row=r, column=0, sticky="w", pady=2)
            entry = ttk.Entry(box, textvariable=var, width=10)
            entry.grid(row=r, column=1, sticky="w", padx=(8, 0), pady=2)
            self.param_entries[label] = entry

    def build_self_section(self, parent):
        box = self.section(parent, "Keep learning")
        ttk.Label(box, text="Learning rate").grid(row=0, column=0, sticky="w")
        self.rate_var = tk.StringVar(value=str(hmm.LEARNING_RATE))
        self.rate_entry = ttk.Entry(box, textvariable=self.rate_var, width=10)
        self.rate_entry.grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.memory_label = ttk.Label(box, text="", foreground="#666", wraplength=230)
        self.memory_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

    def build_run_section(self, parent):
        self.run_button = ttk.Button(parent, text="Run prediction", command=self.run)
        self.run_button.pack(fill="x", pady=(4, 6), ipady=4)
        self.status = ttk.Label(parent, text="Open a CSV to start.", foreground="#666", wraplength=240)
        self.status.pack(anchor="w")

    def build_plots(self, parent):
        # a row of buttons to pick how the results are drawn
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(0, 4))
        ttk.Label(bar, text="View:").pack(side="left")
        self.view = tk.StringVar(value="3d")
        for value, text in (("3d", "3D (drag to rotate)"), ("2d", "2D (top + side)")):
            ttk.Radiobutton(bar, text=text, value=value, variable=self.view,
                            command=self.redraw).pack(side="left", padx=(8, 0))
        self.zoom = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Zoom to the end", variable=self.zoom,
                        command=self.redraw).pack(side="left", padx=(16, 0))
        ttk.Button(bar, text="Reset view", command=self.redraw).pack(side="left", padx=(16, 0))

        self.fig = Figure(figsize=(8, 4.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("motion_notify_event", self.keep_upright)
        self.last_result = None       # kept so the view can be switched without re-running
        self.draw_empty()

    def build_tables(self, parent):
        tabs = ttk.Notebook(parent)
        tabs.pack(fill="x", pady=(8, 0))
        self.pred_table = self.make_table(tabs, ("ahead", "t", "x", "y", "z", "+/-"), height=4)
        self.est_table = self.make_table(tabs, ("t", "report x", "report y", "report z",
                                                "est. x", "est. y", "est. z", "+/-", "heading", "P"), height=6)
        tabs.add(self.pred_table.master, text="Predictions")
        tabs.add(self.est_table.master, text="Current estimate after each report")

    def make_table(self, parent, columns, height):
        frame = ttk.Frame(parent)
        table = ttk.Treeview(frame, columns=columns, show="headings", height=height)
        for c in columns:
            table.heading(c, text=c)
            table.column(c, width=80, anchor="e")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        table.pack(side="left", fill="x", expand=True)
        scroll.pack(side="right", fill="y")
        return table

    # -----------------------------------------------------------------------
    # Reacting to the user
    # -----------------------------------------------------------------------
    def open_file(self):
        path = filedialog.askopenfilename(title="Open track CSV",
                                          filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.load_file(path)

    def load_file(self, path):
        self.track_path = path
        self.file_label.config(text=os.path.basename(path), foreground="#000")
        self.status.config(text="Ready. Click Run prediction.")

    def on_source_change(self):
        """Fill in SIGMA / P_KEEP for the chosen source.  Only hand-set values
        can be typed in.  "Keep learning" only works with the trained model."""
        source = self.source.get()
        if source == "hand":
            self.sigma_var.set(str(hmm.HAND_SIGMA))
            self.p_keep_var.set(str(hmm.HAND_P_KEEP))
            self.box_var.set("1.0")
            note = "Type any values below."
            self.keep_learning.set(False)               # hand-set values never learn
        else:
            note = hmm.load_params("trained")
            self.sigma_var.set(f"{hmm.SIGMA:.3f}")
            self.p_keep_var.set(f"{hmm.P_KEEP:.3f}")
            self.box_var.set(f"{hmm.BOX_SIZE:g}")            # the box size training set
            if self.keep_learning.get():
                note += ". Each Run learns from the open track, saves it into the trained model, then predicts."
        self.source_note.config(text=note)
        editable = "normal" if source == "hand" else "disabled"
        self.param_entries["Sensor noise (sigma)"].config(state=editable)
        self.param_entries["P_KEEP"].config(state=editable)
        self.param_entries["Box size"].config(state=editable)
        self.learn_check.config(state="normal" if source == "trained" else "disabled")
        self.rate_entry.config(state="normal" if self.keep_learning.get() else "disabled")
        self.update_memory_label()

    def update_memory_label(self):
        model = learning.load_model(hmm.HAND_SIGMA, hmm.HAND_P_KEEP)
        self.memory_label.config(text=f"Tracks learned from since training: {model['learned_after_training']}"
                                      "\n(Retrain on the Train tab to start over.)")

    def read_settings(self):
        """Check the typed-in settings.  Returns a dict, or None if one is bad."""
        try:
            settings = {
                "sigma": float(self.sigma_var.get()),
                "p_keep": float(self.p_keep_var.get()),
                "box": float(self.box_var.get()),
                "times": sorted(float(t) for t in self.times_var.get().replace(",", " ").split()),
                "rate": float(self.rate_var.get()),
            }
        except ValueError:
            messagebox.showerror("Settings", "Every setting must be a number "
                                 "(prediction times separated by commas).")
            return None
        problems = []
        if settings["sigma"] <= 0:
            problems.append("Sensor noise must be more than 0.")
        if not 0 < settings["p_keep"] < 1:
            problems.append("P_KEEP must be between 0 and 1.")
        if settings["box"] <= 0:
            problems.append("Box size must be more than 0.")
        elif settings["sigma"] > 0 and settings["box"] < settings["sigma"] / 3:
            # tiny boxes = huge numbers of states: the run would take far too long
            problems.append(f"Box size is too small for this sensor noise (it would take far too long). "
                            f"Use at least sigma / 3 = {settings['sigma'] / 3:.3g}.")
        if not settings["times"] or settings["times"][0] <= 0:
            problems.append("Prediction times must be more than 0.")
        if settings["rate"] < 0:
            problems.append("Learning rate can't be negative.")
        if problems:
            messagebox.showerror("Settings", "\n".join(problems))
            return None
        return settings

    # -----------------------------------------------------------------------
    # Running the HMM (in a background thread so the window stays responsive)
    # -----------------------------------------------------------------------
    def run(self):
        if self.running:
            return
        if not self.track_path:
            messagebox.showinfo("No track", "Open a CSV first.")
            return
        settings = self.read_settings()
        if settings is None:
            return
        self.running = True
        self.run_button.config(state="disabled")
        learn = self.source.get() == "trained" and self.keep_learning.get()
        self.status.config(text="Running..." + (" (learning first)" if learn else ""))
        threading.Thread(target=self.work, args=(settings, self.source.get(), learn), daemon=True).start()

    def work(self, settings, source, learn):
        """The actual HMM run.  Doesn't touch the window (tkinter isn't
        thread-safe); hands its results back with root.after()."""
        try:
            start = time.time()
            times, reports = hmm.read_track(self.track_path)
            hmm.PREDICT_TIMES = settings["times"]
            learned = None
            if source == "hand":
                hmm.set_params(settings["sigma"], settings["p_keep"], settings["box"])
            elif learn:
                # keep learning: learn from this track, save into the trained model
                model = learning.load_model(hmm.HAND_SIGMA, hmm.HAND_P_KEEP)
                before = (model["sigma"], model["p_keep"])
                model = learning.keep_learning(times, reports, model, settings["rate"])
                learning.save_json(learning.TRAINED_FILE, model)
                learned = (before, (model["sigma"], model["p_keep"]))
                hmm.set_params(model["sigma"], model["p_keep"], model.get("box_size", 1.0))
            else:
                hmm.load_params("trained")

            speed = hmm.estimate_speed(times, reports)
            estimates = []
            B = hmm.run_filter(times, reports, speed, estimates=estimates)
            predictions = {t: hmm.summarize(B_t) for t, B_t in hmm.predict_future(B, speed).items()}
            result = {"times": times, "reports": reports, "estimates": estimates,
                      "predictions": predictions, "speed": speed, "learned": learned,
                      "seconds": time.time() - start}
            self.root.after(0, self.show_results, result)
        except Exception as error:                      # show any problem instead of crashing
            self.root.after(0, self.show_error, error)

    def show_error(self, error):
        self.running = False
        self.run_button.config(state="normal")
        self.status.config(text="Error -- see message.")
        # a problem with the file (ValueError) gets its plain message; anything else also shows its type
        text = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
        messagebox.showerror("Error", text)

    # -----------------------------------------------------------------------
    # Showing the results
    # -----------------------------------------------------------------------
    def show_results(self, r):
        self.running = False
        self.run_button.config(state="normal")
        text = f"Done in {r['seconds']:.1f} s. Speed {r['speed']:.2f}, sigma {hmm.SIGMA:.3f}, P_KEEP {hmm.P_KEEP:.3f}."
        if r["learned"]:
            (s0, p0), (s1, p1) = r["learned"]
            text += f"\nLearned: sigma {s0:.3f} -> {s1:.3f}, P_KEEP {p0:.3f} -> {p1:.3f}"
            self.on_source_change()                 # refresh the values, note and counter
        self.status.config(text=text)
        self.draw(r)
        self.fill_tables(r)

    def redraw(self):
        """Draw the last result again (after switching the view or zoom)."""
        if self.last_result:
            self.draw(self.last_result)
        else:
            self.draw_empty()

    def make_axes(self):
        """Clear the figure and make the axes for the chosen view."""
        self.fig.clear()
        if self.view.get() == "3d":
            ax = self.fig.add_subplot(1, 1, 1, projection="3d")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("z")
            ax.set_title("3D view -- drag left/right to turn, up/down to tilt")
            ax.view_init(elev=START_VIEW[0], azim=START_VIEW[1], roll=0)
            # keep the tick numbers and labels on the bottom edges as much as matplotlib allows
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                if hasattr(axis, "set_ticks_position"):
                    axis.set_ticks_position("lower")
                    axis.set_label_position("lower")
            return [ax]
        top = self.fig.add_subplot(1, 2, 1)
        side = self.fig.add_subplot(1, 2, 2)
        for ax, (a, b), title in ((top, ("x", "y"), "Top-down view (x-y)"),
                                  (side, ("x", "z"), "Side view (x-z)")):
            ax.set_xlabel(a)
            ax.set_ylabel(b)
            ax.set_title(title)
            ax.grid(alpha=0.3)
        return [top, side]

    def keep_upright(self, event):
        """While dragging, keep the 3D box right side up: tilt only between
        side-on (0 degrees) and straight down (90 degrees), and never roll."""
        for ax in self.fig.axes:
            if getattr(ax, "name", "") != "3d":
                continue
            elev = min(90, max(0, ax.elev))
            if elev != ax.elev or ax.roll != 0:
                ax.view_init(elev=elev, azim=ax.azim, roll=0)
                self.canvas.draw_idle()

    def draw_empty(self):
        self.make_axes()
        if self.view.get() == "2d":
            self.fig.tight_layout()
        self.canvas.draw()

    def draw(self, r):
        self.last_result = r
        if self.view.get() == "3d":
            self.draw_3d(r)
        else:
            self.draw_2d(r)
        self.canvas.draw()

    def points_to_show(self, r):
        """Which reports/estimates to draw: all of them, or only the last 10 if zoomed."""
        n = 10 if self.zoom.get() else len(r["reports"])
        return r["reports"][-n:], [e["mean"] for e in r["estimates"]][-n:]

    def draw_2d(self, r):
        top, side = self.make_axes()
        reports, path = self.points_to_show(r)
        last = path[-1]
        for ax, (i, j) in ((top, (0, 1)), (side, (0, 2))):
            ax.scatter([p[i] for p in reports], [p[j] for p in reports], s=14,
                       color=REPORT_COLOR, label="reports", zorder=2)
            ax.plot([p[i] for p in path], [p[j] for p in path], color=PATH_COLOR,
                    lw=2, label="HMM estimated path", zorder=3)
            # dashed line from the last estimate through each prediction
            preds = [r["predictions"][t]["mean"] for t in sorted(r["predictions"])]
            ax.plot([last[i]] + [p[i] for p in preds], [last[j]] + [p[j] for p in preds],
                    ls="--", color=PREDICT_COLOR, lw=1, zorder=3)
            for n, t in enumerate(sorted(r["predictions"])):
                s = r["predictions"][t]
                p = s["mean"]
                ax.add_patch(Circle((p[i], p[j]), s["std"], color=PREDICT_COLOR, alpha=0.10, zorder=1))
                # each prediction time gets its own marker shape (see the legend)
                ax.scatter([p[i]], [p[j]], color=PREDICT_COLOR, s=40, zorder=4,
                           marker=MARKERS[n % len(MARKERS)], edgecolors="white", linewidths=0.6,
                           label=f"prediction +{t:g} s" if ax is top else None)
            ax.set_aspect("equal", adjustable="datalim")
            ax.autoscale_view()
        top.legend(fontsize=8, loc="best", framealpha=0.9, title="circles = +/- uncertainty",
                   title_fontsize=7)
        self.fig.tight_layout()

    def draw_3d(self, r):
        """One 3D plot. Gray 'shadows' on the floor show where things are in x-y,
        and thin drop lines connect the predictions to the floor so their height is easy to read."""
        (ax,) = self.make_axes()
        reports, path = self.points_to_show(r)
        last = path[-1]
        preds = [r["predictions"][t] for t in sorted(r["predictions"])]

        # how big the plot needs to be: everything drawn (plus the uncertainty rings, unless zoomed)
        everything = list(reports) + list(path) + [s["mean"] for s in preds]
        if not self.zoom.get():
            for s in preds:
                for sign in (-1, 1):
                    everything.append([v + sign * s["std"] for v in s["mean"]])
        lows = [min(p[k] for p in everything) for k in range(3)]
        highs = [max(p[k] for p in everything) for k in range(3)]
        # same scale on every axis, so a 1-unit move looks the same in every direction
        half = max(h - l for l, h in zip(lows, highs)) / 2 + 0.5
        middle = [(l + h) / 2 for l, h in zip(lows, highs)]
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] - half, middle[1] + half)
        ax.set_zlim(middle[2] - half, middle[2] + half)
        floor = middle[2] - half

        # shadows on the floor (the top-down view, built in)
        ax.plot([p[0] for p in path], [p[1] for p in path], [floor] * len(path),
                color=FLOOR_COLOR, lw=1.5)
        # the actual 3D data
        ax.scatter([p[0] for p in reports], [p[1] for p in reports], [p[2] for p in reports],
                   s=12, color=REPORT_COLOR, label="reports", depthshade=False)
        ax.plot([p[0] for p in path], [p[1] for p in path], [p[2] for p in path],
                color=PATH_COLOR, lw=2, label="HMM estimated path")
        ax.scatter([last[0]], [last[1]], [last[2]], s=50, color=PATH_COLOR,
                   edgecolors="white", label="now", depthshade=False)
        # dashed line from now through each prediction
        ax.plot([last[0]] + [s["mean"][0] for s in preds], [last[1]] + [s["mean"][1] for s in preds],
                [last[2]] + [s["mean"][2] for s in preds], ls="--", color=PREDICT_COLOR, lw=1)

        for n, (t, s) in enumerate(zip(sorted(r["predictions"]), preds)):
            x, y, z = s["mean"]
            ax.scatter([x], [y], [z], s=50, color=PREDICT_COLOR, marker=MARKERS[n % len(MARKERS)],
                       edgecolors="white", label=f"prediction +{t:g} s", depthshade=False)
            ax.plot([x, x], [y, y], [floor, z], color=PREDICT_COLOR, lw=0.8, alpha=0.5)   # drop line
            ax.scatter([x], [y], [floor], s=15, color=FLOOR_COLOR, depthshade=False)        # its shadow
            # the +/- uncertainty as a see-through ring around the prediction, flat in x-y
            # (skipped when zoomed in and the ring is bigger than the plot -- see the table for +/-)
            if self.zoom.get() and s["std"] > half:
                continue
            ring = [k * 6.2832 / 40 for k in range(41)]
            ax.plot([x + s["std"] * math.cos(a) for a in ring], [y + s["std"] * math.sin(a) for a in ring],
                    [z] * len(ring), color=PREDICT_COLOR, lw=1, alpha=0.35)

        # legend to the left of the plot so it never covers the data
        self.fig.subplots_adjust(left=0.22, right=1.0, bottom=0.02, top=0.93)
        self.fig.legend(*ax.get_legend_handles_labels(), loc="upper left", fontsize=8, framealpha=0.9,
                        title="rings = +/- uncertainty\ngray = shadow on the floor", title_fontsize=7)

    def fill_tables(self, r):
        for table in (self.pred_table, self.est_table):
            table.delete(*table.get_children())
        last_t = r["times"][-1]
        for t in sorted(r["predictions"]):
            s = r["predictions"][t]
            x, y, z = s["mean"]
            self.pred_table.insert("", "end", values=(f"{t:g} s", f"{last_t + t:.2f}",
                                                      f"{x:.2f}", f"{y:.2f}", f"{z:.2f}", f"{s['std']:.2f}"))
        for t, rep, s in zip(r["times"], r["reports"], r["estimates"]):
            x, y, z = s["mean"]
            self.est_table.insert("", "end", values=(f"{t:.2f}", *(f"{v:.2f}" for v in rep),
                                                     f"{x:.2f}", f"{y:.2f}", f"{z:.2f}",
                                                     f"{s['std']:.2f}", s["dir"], f"{s['dir_prob']:.2f}"))




# ===========================================================================
# Running the other scripts from the window
# ===========================================================================
class JobRunner:
    """Runs one of the project's scripts as a separate program (exactly as if
    it were typed into a terminal), sends each line it prints back to the
    window, and can stop it.  Only one job runs at a time."""

    def __init__(self, root):
        self.root = root
        self.process = None
        self.lines = queue.Queue()        # lines printed by the job, waiting to be shown

    def busy(self):
        return self.process is not None

    def start(self, args, on_line, on_done):
        """args: what goes after "python", e.g. ["evaluate.py"] (a script in src/).
        on_line(text) is called for each printed line; on_done(exit_code) at the end."""
        options = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       encoding="utf-8", errors="replace", cwd=APP_DIR,
                       env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW   # no black terminal window
        else:
            options["start_new_session"] = True                      # so Stop can end its helpers too
        if args[0].endswith(".py"):
            args = [os.path.join("src", args[0])] + args[1:]      # the scripts live in src/
        self.process = subprocess.Popen([sys.executable, "-u"] + args, **options)
        self.on_line, self.on_done = on_line, on_done
        threading.Thread(target=self.read_output, args=(self.process,), daemon=True).start()
        self.root.after(100, self.show_output)

    def read_output(self, process):
        """(background thread) collect printed lines, then the exit code."""
        for line in process.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(("DONE", process.wait()))

    def show_output(self):
        """(window thread) show any new lines; check again in 0.1 s."""
        while not self.lines.empty():
            item = self.lines.get()
            if isinstance(item, tuple):                  # the job finished
                self.process = None
                self.on_done(item[1])
                return
            self.on_line(item)
        self.root.after(100, self.show_output)

    def stop(self):
        """End the job (and the helper processes it started)."""
        if not self.process:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)


class JobPanel:
    """A log box plus a Stop button and a status line, shared by the
    Train / Test / Results tabs."""

    def __init__(self, parent, runner, height=12):
        self.runner = runner
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(6, 4))
        self.status = ttk.Label(bar, text="", foreground="#666")
        self.status.pack(side="left")
        self.stop_button = ttk.Button(bar, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="right")
        self.log = scrolledtext.ScrolledText(parent, height=height, font=("Consolas", 9), wrap="none")
        self.log.pack(fill="both", expand=True)
        self.log.tag_config("ok", foreground="#1e7d32")
        self.log.tag_config("bad", foreground="#c62828")
        self.log.tag_config("note", foreground="#2a6fdb")
        self.buttons = []                 # buttons to disable while a job runs
        self.on_line = None

    def run(self, args, label, on_done=None, on_line=None):
        """Start a script.  on_done(code) runs when it ends; on_line(line) runs for
        every line it prints.  Returns False if another job is still running."""
        if self.runner.busy():
            messagebox.showinfo("Busy", "Another job is still running. Wait for it or press Stop.")
            return False
        self.on_line = on_line
        self.log.delete("1.0", "end")
        shown = "src/learn_params.py  (with this tab's settings)" if args[0] == "-c" else "src/" + " ".join(args)
        self.write(f"> python {shown}\n", "note")
        self.stopped_by_user = False
        self.started = time.time()
        self.status.config(text=f"{label}... (running)")
        self.stop_button.config(state="normal")
        for b in self.buttons:
            b.config(state="disabled")
        self.label, self.after_done = label, on_done
        self.runner.start(args, self.add_line, self.finished)
        return True

    def add_line(self, line):
        tag = None
        if line.rstrip().endswith(" ok") or line.strip() in ("ok", "OK"):    # "ok" can be on its own line
            tag = "ok"
        elif "FAIL" in line or "Error" in line or "ERROR" in line:
            tag = "bad"
        self.write(line + "\n", tag)
        if self.on_line:
            self.on_line(line)

    def write(self, text, tag=None):
        self.log.insert("end", text, tag)
        self.log.see("end")

    def finished(self, code):
        minutes = (time.time() - self.started) / 60
        self.stop_button.config(state="disabled")
        for b in self.buttons:
            b.config(state="normal")
        if code == 0:
            self.status.config(text=f"{self.label}: done ({minutes:.1f} min)", foreground="#1e7d32")
        elif self.stopped_by_user:
            self.status.config(text=f"{self.label}: stopped", foreground="#c62828")
            self.write("\n(stopped)\n", "bad")
        else:
            self.status.config(text=f"{self.label}: stopped or failed (see log)", foreground="#c62828")
        if self.after_done:
            self.after_done(code)

    def stop(self):
        self.stopped_by_user = True
        self.runner.stop()


class ImageView:
    """Shows a saved graph (PNG) inside the window."""

    def __init__(self, parent):
        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(1, 1, 1)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.show(None)

    def show(self, path):
        self.ax.clear()
        self.ax.axis("off")
        if path and os.path.exists(path):
            self.ax.imshow(matplotlib.image.imread(path))
        else:
            self.ax.text(0.5, 0.5, "No graph yet", ha="center", va="center", color="#888",
                         transform=self.ax.transAxes)
        self.fig.tight_layout(pad=0.2)
        self.canvas.draw()


class TrainingGraph(ImageView):
    """The Train tab's graph.  While training runs it draws P_KEEP and the
    prediction error live, one point per gradient descent step (read from the
    lines training prints).  When training ends it shows the saved curves."""

    def start(self):
        """Clear the graph and get ready to draw a new training run."""
        self.steps, self.p_keeps, self.errors = [], [], []
        self.sigma_text = ""
        self.fig.clear()
        self.ax_p = self.fig.add_subplot(1, 2, 1)
        self.ax_err = self.fig.add_subplot(1, 2, 2)
        self.redraw()

    def read_line(self, line):
        """Use one printed line of training, if it has numbers we want."""
        found = re.search(r"sigma = ([\d.]+)", line)                 # "   sigma = 0.700"
        if found:
            self.sigma_text = f"sigma learned: {float(found.group(1)):.3f}"
            self.redraw()
        found = re.search(r"step\s+(\d+): P_KEEP ([\d.]+)\s+prediction error ([\d.]+)", line)
        if found:                                                      # "  step  3: P_KEEP 0.640   prediction error 3.41"
            self.steps.append(int(found.group(1)))
            self.p_keeps.append(float(found.group(2)))
            self.errors.append(float(found.group(3)))
            self.redraw()

    def redraw(self):
        for ax, values, title, color in ((self.ax_p, self.p_keeps, "P_KEEP (gradient descent)", PATH_COLOR),
                                         (self.ax_err, self.errors, "Prediction error on each batch", PREDICT_COLOR)):
            ax.clear()
            ax.plot(self.steps, values, marker="o", ms=3, color=color)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("step")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))     # whole-number steps
            ax.grid(alpha=0.3)
        self.ax_p.set_ylabel("P_KEEP")
        self.ax_err.set_ylabel("avg distance from truth")
        self.fig.suptitle("Training live -- " + (self.sigma_text or "learning sigma..."), fontsize=10)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def show(self, path):
        self.fig.clear()                           # back to one picture
        self.ax = self.fig.add_subplot(1, 1, 1)
        super().show(path)


# ===========================================================================
# Train tab
# ===========================================================================
class TrainTab:
    """Make the test / training data and train the model."""

    def __init__(self, parent, runner, on_trained):
        self.on_trained = on_trained
        left = ttk.Frame(parent, padding=12)
        left.pack(side="left", fill="y")
        right = ttk.Frame(parent, padding=(0, 12, 12, 12))
        right.pack(side="left", fill="both", expand=True)

        box = ttk.LabelFrame(left, text="1. Data", padding=10)
        box.pack(fill="x", pady=(0, 10))
        ttk.Label(box, text="Makes the sample track, 50 test\ntracks and 100 training tracks\n"
                            "(the same ones every time).", foreground="#666").pack(anchor="w")
        self.data_button = ttk.Button(box, text="Make test and training data", command=self.make_data)
        self.data_button.pack(fill="x", pady=(6, 0))

        box = ttk.LabelFrame(left, text="2. Train the model", padding=10)
        box.pack(fill="x", pady=(0, 10))
        self.settings = {}
        for r, (label, name, value) in enumerate((
                ("Learning rate", "LEARNING_RATE", learn_params.LEARNING_RATE),
                ("Tracks per step (batch)", "BATCH_SIZE", learn_params.BATCH_SIZE),
                ("Passes (epochs)", "EPOCHS", learn_params.EPOCHS),
                ("Starting P_KEEP", "START_P_KEEP", learn_params.START_P_KEEP))):
            ttk.Label(box, text=label).grid(row=r, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=str(value))
            ttk.Entry(box, textvariable=var, width=8).grid(row=r, column=1, sticky="w", padx=(8, 0))
            self.settings[name] = var
        ttk.Label(box, text="About 7 minutes.", foreground="#666").grid(row=4, column=0, columnspan=2,
                                                                       sticky="w", pady=(6, 0))
        self.train_button = ttk.Button(box, text="Train model", command=self.train)
        self.train_button.grid(row=5, column=0, columnspan=2, sticky="we", pady=(6, 0))
        self.result = ttk.Label(left, text="", wraplength=230)
        self.result.pack(anchor="w")
        self.show_trained()

        ttk.Label(right, text="Training curves", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.graph = TrainingGraph(right)
        self.graph.show(os.path.join("results", "training_curves.png"))
        self.training = False             # True while a training run is going
        self.panel = JobPanel(right, runner, height=9)
        self.panel.buttons = [self.data_button, self.train_button]

    def show_trained(self):
        saved = learning.load_json(learning.TRAINED_FILE)
        if saved:
            self.result.config(text=f"Trained model: sigma {saved['sigma']:.3f}, P_KEEP {saved['p_keep']:.3f}, "
                                    f"box {saved.get('box_size', 1.0):g} "
                                    f"({saved['tracks']} tracks)")
        else:
            self.result.config(text="No trained model yet.")

    def make_data(self):
        self.panel.run(["generate_tracks.py"], "Making data")

    def train(self):
        try:
            values = {"LEARNING_RATE": float(self.settings["LEARNING_RATE"].get()),
                      "BATCH_SIZE": int(self.settings["BATCH_SIZE"].get()),
                      "EPOCHS": int(self.settings["EPOCHS"].get()),
                      "START_P_KEEP": float(self.settings["START_P_KEEP"].get())}
        except ValueError:
            messagebox.showerror("Settings", "Learning rate and starting P_KEEP are numbers; "
                                             "batch and epochs are whole numbers.")
            return
        if values["LEARNING_RATE"] <= 0 or values["BATCH_SIZE"] < 1 or values["EPOCHS"] < 1 \
                or not learning.P_KEEP_MIN <= values["START_P_KEEP"] <= learning.P_KEEP_MAX:
            messagebox.showerror("Settings", "Learning rate > 0, batch and epochs at least 1, starting "
                                 f"P_KEEP between {learning.P_KEEP_MIN} and {learning.P_KEEP_MAX}.")
            return
        # same as "python learn_params.py", with this tab's settings
        code = "import os, sys; sys.path.insert(0, os.path.abspath('src')); import learn_params as L; " + "; ".join(f"L.{k} = {v}" for k, v in values.items()) + "; L.main()"
        if self.panel.run(["-c", code], "Training", self.trained, on_line=self.graph.read_line):
            self.graph.start()            # clear the graph for the live curves
            self.training = True
            self.on_trained()             # grays out Test and Results while training runs

    def trained(self, code):
        self.training = False
        self.graph.show(os.path.join("results", "training_curves.png"))
        self.show_trained()
        self.on_trained()


# ===========================================================================
# Test tab
# ===========================================================================
class TestTab:
    """Run the code tests (does the code work?  Not: how good is the model?)."""

    def __init__(self, parent, runner):
        top = ttk.Frame(parent, padding=12)
        top.pack(fill="x")
        self.code_button = ttk.Button(top, text="Run code tests  (~25 s)",
                                      command=lambda: self.run("test_code.py", "Code tests"))
        self.code_button.pack(side="left")
        self.summary = ttk.Label(top, text="", font=("TkDefaultFont", 11, "bold"))
        self.summary.pack(side="left", padx=12)
        ttk.Label(parent, text="  Checks that the CODE works (probabilities add up to 1, steps match hand-worked "
                               "numbers, learning steps the right way).  How good the MODEL is: see Train > Results.",
                  foreground="#666").pack(anchor="w", padx=12)
        body = ttk.Frame(parent, padding=(12, 0, 12, 12))
        body.pack(fill="both", expand=True)
        # left: one row per test, PASS or FAIL.  right: everything the tests printed
        left = ttk.Frame(body)
        left.pack(side="left", fill="y", padx=(0, 12))
        ttk.Label(left, text="Checklist", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(6, 4))
        self.checklist = ttk.Treeview(left, columns=("result", "test"), show="headings", height=24)
        self.checklist.heading("result", text="result")
        self.checklist.heading("test", text="test")
        self.checklist.column("result", width=60, anchor="center")
        self.checklist.column("test", width=330, anchor="w")
        self.checklist.tag_configure("pass", foreground="#1e7d32")
        self.checklist.tag_configure("fail", foreground="#c62828")
        self.checklist.pack(fill="y", expand=True)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        self.panel = JobPanel(right, runner, height=24)
        self.panel.buttons = [self.code_button]
        self.current = None               # (row id) of the test whose result we're waiting for

    def run(self, script, label):
        self.summary.config(text="")
        self.checklist.delete(*self.checklist.get_children())
        self.current = None
        self.panel.run([script], label, lambda code: self.done(label, code), on_line=self.read_line)

    def read_line(self, line):
        """Fill in the checklist from what unittest prints:
             test_rows_add_up_to_one (__main__.TransitionTable...) ... ok
           or, when a test prints its numbers, the name line, then the numbers,
           then "ok" (or FAIL / ERROR) on a line of its own."""
        found = re.match(r"(test_\w+) \(", line)
        if found:                                           # a new test starts
            name = found.group(1)[len("test_"):].replace("_", " ")   # test_beats_x -> "beats x"
            self.current = self.checklist.insert("", "end", values=("...", name))
            self.checklist.see(self.current)
        if self.current is None:
            return
        words = line.replace("...", " ").split()
        if words and words[-1] == "ok":
            self.mark("PASS", "pass")
        elif words and words[-1] in ("FAIL", "ERROR"):
            self.mark("FAIL", "fail")
        elif words and words[-1] == "skipped" or "skipped" in line:
            self.mark("skipped", "fail")

    def mark(self, result, tag):
        name = self.checklist.item(self.current, "values")[1]
        self.checklist.item(self.current, values=(result, name), tags=(tag,))
        self.current = None

    def done(self, label, code):
        results = [self.checklist.item(row, "values")[0] for row in self.checklist.get_children()]
        passed = results.count("PASS")
        failed = len(results) - passed
        if code == 0:
            self.summary.config(text=f"{label}: all {passed} passed", foreground="#1e7d32")
        else:
            self.summary.config(text=f"{label}: {failed} failed, {passed} passed", foreground="#c62828")


# ===========================================================================
# Results tab
# ===========================================================================
GRAPHS = {"Error vs. time ahead": "error_vs_time.png",
          "Failure analysis": "failure_analysis.png"}


class ResultsTab:
    """Run the full evaluation and look at its tables and graphs."""

    def __init__(self, parent, runner):
        top = ttk.Frame(parent, padding=12)
        top.pack(fill="x")
        self.run_button = ttk.Button(top, text="Evaluate model  (~2-5 min)", command=self.run)
        self.run_button.pack(side="left")
        self.fail_button = ttk.Button(top, text="Analyze failures  (~1 min)", command=self.analyze)
        self.fail_button.pack(side="left", padx=(8, 0))
        ttk.Button(top, text="Open results folder", command=self.open_folder).pack(side="left", padx=8)
        ttk.Label(top, text="Graph:").pack(side="left", padx=(16, 4))
        self.choice = tk.StringVar(value=list(GRAPHS)[0])
        pick = ttk.Combobox(top, textvariable=self.choice, values=list(GRAPHS), state="readonly", width=24)
        pick.pack(side="left")
        pick.bind("<<ComboboxSelected>>", lambda e: self.show_graph())

        body = ttk.Frame(parent, padding=(12, 0, 12, 12))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))

        ttk.Label(left, text="Average error on the 50 test tracks (lower is better)",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        cols = ("method", "ahead", "mean error", "std", "closer than stays put")
        self.table = ttk.Treeview(left, columns=cols, show="headings", height=15)
        for c, w in zip(cols, (130, 55, 80, 55, 140)):
            self.table.heading(c, text=c)
            self.table.column(c, width=w, anchor="w" if c == "method" else "e")
        self.table.pack(fill="x")
        self.panel = JobPanel(left, runner, height=8)
        self.panel.buttons = [self.run_button, self.fail_button]

        self.graph = ImageView(right)
        self.load_results()

    def run(self):
        self.panel.run(["evaluate.py"], "Evaluation", lambda code: self.load_results())

    def analyze(self):
        def done(code):
            self.choice.set("Failure analysis")
            self.show_graph()
        self.panel.run(["analyze_failures.py"], "Failure analysis", done)

    def load_results(self):
        self.table.delete(*self.table.get_children())
        path = os.path.join("results", "results_table.csv")
        if os.path.exists(path):
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    closer = "--" if row["method"] == "Stays put" else f"{row['tracks_closer_than_stays_put']} / 50"
                    self.table.insert("", "end", values=(row["method"], f"{row['seconds_ahead']} s",
                                                         row["mean_error"], row["std_error"], closer))
        self.show_graph()

    def show_graph(self):
        self.graph.show(os.path.join("results", GRAPHS[self.choice.get()]))

    def open_folder(self):
        folder = os.path.join(APP_DIR, "results")
        os.makedirs(folder, exist_ok=True)
        if os.name == "nt":
            os.startfile(folder)
        else:
            subprocess.Popen(["xdg-open", folder])


# ===========================================================================
# The whole window
# ===========================================================================
class App:
    def __init__(self, root):
        root.title("HMM Location Predictor")
        root.geometry("1220x800")
        root.minsize(1000, 680)
        runner = JobRunner(root)
        # two halves: USE the model (Predict) or TRAIN it (Train, with its own tabs)
        halves = ttk.Notebook(root)
        halves.pack(fill="both", expand=True)
        use_half = ttk.Frame(halves)
        train_half = ttk.Frame(halves)
        tests_spot = ttk.Frame(halves)
        halves.add(use_half, text="   Predict (use the model)   ")
        halves.add(train_half, text="   Train (train and evaluate the model)   ")
        halves.add(tests_spot, text="   Code tests (for programmers)   ")   # checks the code, not the HMM
        self.predict = PredictTab(use_half, root)

        self.train_tabs = ttk.Notebook(train_half)
        self.train_tabs.pack(fill="both", expand=True, padx=6, pady=6)
        frames = {name: ttk.Frame(self.train_tabs) for name in ("Train", "Results")}
        for name, frame in frames.items():
            self.train_tabs.add(frame, text=f"  {name}  ")
        self.train = TrainTab(frames["Train"], runner, on_trained=self.model_changed)
        self.test = TestTab(tests_spot, runner)
        self.results = ResultsTab(frames["Results"], runner)
        self.update_tabs()

        def on_close():
            runner.stop()                 # don't leave a job running in the background
            root.destroy()
        root.protocol("WM_DELETE_WINDOW", on_close)

    def model_changed(self):
        """Training started or finished: refresh Predict and gray out / enable tabs."""
        self.predict.on_source_change()
        self.update_tabs()

    def update_tabs(self):
        """Results needs a trained model, so it's grayed out until there is one,
        and while training is running.  (Code tests don't need a model.)"""
        ready = os.path.exists(learning.TRAINED_FILE) and not self.train.training
        self.train_tabs.tab(1, state="normal" if ready else "disabled")      # Results


def main():
    # work from the project folder, so model/, data/ and results/ are found even
    # if the GUI was started from somewhere else (e.g. by double-clicking)
    os.chdir(APP_DIR)
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
