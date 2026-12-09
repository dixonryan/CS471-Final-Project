# ARCHIVE: Lesson 36 checkpoint (old)

> **This is the earlier "Ugly but Functional" checkpoint, kept for reference.**
> The final project is at the top of this repository: see the [main README](../README.md)
> and double-click `Start HMM Predictor.pyw` there.
>
> Everything below is the checkpoint's original README, with its links updated for this folder.

---

# CS471 Final Project: HMM Location Predictor (checkpoint)

Predicts where a moving object will be, using a Hidden Markov Model and the forward algorithm on noisy 3D location reports. Plain Python, no libraries.

## 📘 Start here: [Tutorial (PDF)](HMM_Predictor_Tutorial.pdf)
^Note: There are already test cases, etc, generated for you in the repo

## Documentation

- **[HMM Predictor Tutorial](HMM_Predictor_Tutorial.pdf)**: walkthrough of how to use the predictor
- **[HMM Predictor Documentation](HMM_Predictor_Documentation.pdf)**: full write-up of the model and implementation
- **[Final Project Guide](471_Final_Project_Guide.pdf)**: course assignment guide

## Quick start

```
cd ARCHIVE_L36_CHECKPOINT
python generate_tracks.py           # makes test_track.csv plus 50 test tracks and answer keys
python hmm_predict.py test_track.csv
```

The input CSV needs a header row `t,x,y,z` (t in seconds). The program prints a current position estimate for each report, then predicts the position 2, 5 and 10 seconds after the last report, with uncertainty.

## Files

| Path | What it is |
|---|---|
| [hmm_predict.py](hmm_predict.py) | The HMM predictor |
| [generate_tracks.py](generate_tracks.py) | Generates synthetic test tracks and answer keys |
| [predictions/](predictions/) | Predictor output for the 50 test tracks |
| [AI_Test.zip](AI_Test.zip) | Archive of the test predictions |
