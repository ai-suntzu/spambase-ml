# Spambase: spam or not spam?

> **Work in progress.** I'm writing the model code by hand, blank by blank (see [LEARNING_PLAN.md](LEARNING_PLAN.md)). The results and charts below come from the reference run; the answer key stays off GitHub until my blanks are done.

GitHub and AI made me love tech. This is one of a few fun projects I'm building to give something back to the community that taught me. I'm learning machine learning (Andrew Ng's course) and Python while directing AI, and this repo is the learning made public: a complete spam classifier, with the key steps written by hand so you can learn from it too.

Logistic regression from scratch in numpy, the same model in scikit-learn, and a random forest, all on the UCI Spambase data (4,601 emails, 57 numeric features, 39.4% spam).

## Results (20% held-out test set, 921 emails)

| Model | Accuracy | Precision | Recall | F1 | Good emails lost (false positives) |
|---|---|---|---|---|---|
| Baseline: always guess "not spam" | 0.606 | n/a | n/a | n/a | 0 |
| Logistic regression, from scratch (numpy) | 0.920 | 0.916 | 0.876 | 0.896 | 29 |
| Logistic regression, scikit-learn | 0.929 | 0.921 | 0.898 | 0.909 | 28 |
| Random forest (200 trees) | 0.945 | 0.948 | 0.909 | 0.928 | 18 |

The from-scratch model is within about a point of scikit-learn's, which is the check that the hand-written gradient descent is correct. Exact numbers are in `metrics.json` (fixed random seed, so they reproduce).

**Why false positives matter.** A good email filed as spam (an invoice, a job offer) can go unseen, while spam in the inbox is only annoying. Raising the random forest's threshold shows the trade-off:

| Threshold | Good emails lost | Spam missed | Precision | Recall |
|---|---|---|---|---|
| 0.5 | 18 | 33 | 0.948 | 0.909 |
| 0.7 | 5 | 54 | 0.984 | 0.851 |
| 0.9 | 3 | 126 | 0.988 | 0.653 |

## Charts

| | |
|---|---|
| ![Model comparison](charts/04_model_comparison.png) | ![Confusion matrices](charts/03_confusion_matrices.png) |
| ![Loss curve](charts/02_loss_curve.png) | ![Threshold trade-off](charts/05_threshold_tradeoff.png) |
| ![Spam words](charts/01_top_spam_features.png) | ![Forest importance](charts/06_forest_importance.png) |

## Run it

A **venv** (virtual environment) is a private folder of Python packages for one project. It keeps this project's libraries from clashing with anything else on your computer, and you can delete the folder to undo it.

```
python -m venv .venv
.venv\Scripts\activate          # Windows. On Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/run_all.py           # trains everything, writes charts/ and metrics.json (stops at the first empty blank)
jupyter lab                     # then open spambase.ipynb
```

The data downloads automatically into `data/` the first time (from the UCI repository).

## Learn from it: the YOUR TURN blanks

In `src/blanks.py` there are 12 small functions marked `# YOUR TURN (n)`, from easy (count the spam) to medium (the gradient). Each has a goal, a hint and an expected output. The project stops with a friendly message at the first empty blank. Check your work with `python src/check_blanks.py`. The week-by-week path is in [LEARNING_PLAN.md](LEARNING_PLAN.md), and [HOW_TO_DIRECT_AI.md](HOW_TO_DIRECT_AI.md) covers working with an AI on Python.

## What I learned

To be written in my own words once all 12 blanks pass.

## Project layout

```
src/            data.py, models.py, run_all.py, blanks.py (YOUR TURN), check_blanks.py
spambase.ipynb  the notebook (blanks empty)
charts/         PNG charts   metrics.json  results from the last full run
```

## Data source and license

UCI Machine Learning Repository, Spambase (donors: Mark Hopkins, Erik Reeber, George Forman, Jaap Suermondt, Hewlett-Packard Labs, 1999): https://archive.ics.uci.edu/dataset/94/spambase. The UCI page lists it under the Creative Commons Attribution 4.0 (CC BY 4.0) license; re-check the page before redistributing the data files. Code in this repo: add your own license (MIT is a common choice) before publishing.

Course link: Andrew Ng, Machine Learning Specialization, week 3 (logistic regression): https://www.coursera.org/specializations/machine-learning-introduction
