"""
Start HMM Predictor.pyw -- DOUBLE-CLICK THIS FILE to open the program.

(The .pyw ending tells Windows to open the window without a black terminal
window behind it.  Python must be installed from python.org.)

The program needs one extra library, matplotlib, for its plots.  If it isn't
installed yet, this shows a small window with an "Install matplotlib" button
that installs it (needs internet, about a minute), then opens the program.
"""

import os
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk

HERE = os.path.dirname(os.path.abspath(__file__))   # the project folder, wherever it was downloaded
os.chdir(HERE)                                      # so the program finds data/, model/ and results/
sys.path.insert(0, os.path.join(HERE, "src"))      # the program's code is in src/


def have_matplotlib():
    try:
        import matplotlib          # noqa: F401
        return True
    except ImportError:
        return False


def open_program():
    import gui
    gui.main()


def install_then_open():
    """Small window that installs matplotlib with pip, then opens the program."""
    win = tk.Tk()
    win.title("HMM Location Predictor -- setup")
    win.geometry("520x300")
    frame = ttk.Frame(win, padding=16)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="One-time setup", font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
    ttk.Label(frame, wraplength=480, text="This program needs matplotlib (a plotting library), which isn't "
              "installed yet. Click Install (needs internet, about a minute).").pack(anchor="w", pady=(4, 8))
    log = tk.Text(frame, height=8, font=("Consolas", 8))
    button = ttk.Button(frame, text="Install matplotlib")
    button.pack(anchor="w")
    log.pack(fill="both", expand=True, pady=(8, 0))
    lines = []
    result = {}

    def work():
        options = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen([sys.executable, "-m", "pip", "install", "matplotlib"], **options)
        for line in proc.stdout:
            lines.append(line)
        result["code"] = proc.wait()

    def poll():
        while lines:
            log.insert("end", lines.pop(0))
            log.see("end")
        if "code" not in result:
            win.after(200, poll)
        elif result["code"] == 0:
            win.destroy()
            open_program()
        else:
            log.insert("end", "\nInstall failed. Check the internet connection and try again, or run\n"
                              "    pip install matplotlib\nin PowerShell.\n")
            button.config(state="normal")

    def start():
        button.config(state="disabled")
        log.insert("end", "Installing matplotlib...\n")
        threading.Thread(target=work, daemon=True).start()
        win.after(200, poll)

    button.config(command=start)
    win.mainloop()


if have_matplotlib():
    open_program()
else:
    install_then_open()
