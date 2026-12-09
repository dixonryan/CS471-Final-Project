# CS471 Final Project: HMM Location Predictor

C1C Ryan and C1C Castellanos

A Hidden Markov Model that estimates a moving object's true position from noisy, unevenly timed 3D location reports and predicts where it will be 2, 5 and 10 seconds after the last report. It learns its own parameters. On 50 test tracks it never trained on, it has **30% less error than assuming the object stays where it was last seen**, 10 seconds ahead.

## 📘 The final project is in [`final_submission/`](final_submission/)

- **Start here:** [final_submission/README.md](final_submission/README.md), with setup, how to run everything, and how to reproduce the results
- **Final report:** [final_submission/docs/HMM_Final_Report.pdf](final_submission/docs/HMM_Final_Report.pdf)
- **Tutorial:** [final_submission/docs/HMM_Predictor_Tutorial.pdf](final_submission/docs/HMM_Predictor_Tutorial.pdf)
- **Full documentation:** [final_submission/docs/HMM_Predictor_Documentation.pdf](final_submission/docs/HMM_Predictor_Documentation.pdf)

Quick start: install Python 3.8+, download this repository, open `final_submission`, and double-click **`Start HMM Predictor.pyw`** (it offers to install matplotlib, the one dependency, if it's missing).

## Repository layout

| Path | What it is |
|---|---|
| [final_submission/](final_submission/) | **The final project (Lesson 41):** the program, data, results, tests, report and guides |
| [checkpoint/](checkpoint/) | The earlier "Ugly but Functional" checkpoint (Lesson 36): terminal-only predictor and its test tracks |
| [471_Final_Project_Guide.pdf](471_Final_Project_Guide.pdf) | Course assignment guide |
