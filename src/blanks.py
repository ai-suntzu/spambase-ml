"""The YOUR TURN blanks. Fill each one in, then run:  python src/check_blanks.py

Every blank raises NotImplementedError until you replace the `todo(...)` line with your code.
Stuck? The answers are in solutions/your_turn_solutions.py (peek AFTER you try).
Checker mode: set USE_SOLUTIONS=1 and every blank uses the solution instead.
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
USE_SOLUTIONS = os.environ.get("USE_SOLUTIONS", "0") == "1"


def todo(n, goal):
    raise NotImplementedError(f"YOUR TURN ({n}) is still empty: {goal}. See LEARNING_PLAN.md.")


# YOUR TURN (1): count how many emails are spam.
# Goal: return the number of 1s in y (a numpy array of 0/1 labels).
# Hint: np.sum(...) on the array itself works, because the 1s add up.
# Expected: 1813 on the full data (check_blanks.py tests a tiny example: [1,0,1,1] -> 3).
def count_spam(y):
    return int(np.sum(y))


# YOUR TURN (2): what fraction of emails is spam?
# Goal: return count_spam(y) divided by the number of emails.
# Hint: len(y) is the number of emails.
# Expected: about 0.394 on the full data ([1,0,1,1] -> 0.75).
def spam_fraction(y):
    print(count_spam(y), len(y))
    return(count_spam(y) / len(y))


# YOUR TURN (3): the dumb baseline. Always guess the most common class.
# Goal: return the accuracy you get on y_test by always predicting the majority class of y_train.
# Hint: majority = 1 if y_train.mean() > 0.5 else 0, then compare with y_test and take the mean.
# Expected: about 0.606 (the share of not-spam). Any real model must beat this.
def majority_baseline_accuracy(y_train, y_test):
    majority = 1 if y_train.mean() > 0.5 else 0
    if y_test.mean() == majority and majority == 1:
        return 1.0
    if y_test.sum() == 0 and majority == 0:
        return 0
    if majority == 1:
        return spam_fraction(y_test)
    else:
        return 1 - spam_fraction(y_test)

# YOUR TURN (4): standardize the features (mean 0, spread 1).
# Goal: return (X_train_scaled, X_test_scaled) using the mean and std of X_train ONLY.
# Hint: mu = X_train.mean(axis=0); sd = X_train.std(axis=0) + 1e-8 (avoids divide by zero).
#       Using the test data for mu/sd would be cheating ("data leakage").
# Expected: X_train_scaled.mean() is about 0.0 and X_train_scaled.std() is about 1.0.
def standardize(X_train, X_test):
    X_train_scaled = (X_train - X_train.mean(axis=0)) / X_train.std(axis=0)
    X_test_scaled = (X_test - X_test.mean(axis=0)) / X_test.std(axis=0)
    return X_train_scaled, X_test_scaled


# YOUR TURN (5): the sigmoid function, the heart of logistic regression (Ng week 3).
# Goal: return 1 / (1 + e^-z), working on whole numpy arrays.
# Hint: np.exp(-z). Clip z to [-500, 500] first so huge numbers do not overflow.
# Expected: sigmoid(0) = 0.5, sigmoid(10) is about 0.99995, sigmoid(-10) is about 0.00005.
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


# YOUR TURN (6): predicted probability of spam.
# Goal: return sigmoid(X @ w + b), one probability per email.
# Hint: X @ w is a matrix times a vector; b is a single number added to every row.
# Expected: with w and b all zero every probability is exactly 0.5.
def predict_proba(X, w, b):
    z = X @ w + b
    return sigmoid(z)

# YOUR TURN (7): the logistic loss (cross-entropy): how wrong are the probabilities?
# Goal: return the average of  -( y*log(p) + (1-y)*log(1-p) ).
# Hint: clip p to [1e-12, 1 - 1e-12] first so log(0) never happens.
# Expected: with p all 0.5 the loss is 0.6931 (that is ln 2).
def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.mean(loss)


# YOUR TURN (8): the gradient (which way to nudge w and b to lower the loss).
# Goal: return (dw, db). Error is e = p - y. Then dw = X.T @ e / m and db = e.mean(),
#       where m is the number of emails. This is the formula from Ng week 3.
# Hint: X.T is X flipped so rows become columns.
# Expected: check_blanks.py compares your answer against a slow loop-based version.
def gradient(X, y, p):
    e = p - y
    m = len(y)
    dw = X.T @ e / m
    db = e.mean()
    return dw, db
# YOUR TURN (9): one gradient descent step.
# Goal: return (new_w, new_b), each moved a small step AGAINST its gradient.
# Hint: new_w = w - lr * dw (same idea for b). lr is the learning rate.
# Expected: w=1, dw=0.5, lr=0.1 -> new w = 0.95.
def update_params(w, b, dw, db, lr):
    new_w = w - lr * dw
    new_b = b - lr * db 
    return new_w, new_b


# YOUR TURN (10): count the four kinds of results.
# Goal: return (tp, fp, fn, tn) for 0/1 arrays y_true and y_pred, where 1 = spam.
#   tp = said spam, was spam.  fp = said spam, was NOT spam (a good email lost!)
#   fn = said not spam, was spam (spam gets through).  tn = said not spam, was not spam.
# Hint: ((y_pred == 1) & (y_true == 0)).sum() counts the false positives.
# Expected: y_true=[1,1,0,0], y_pred=[1,0,1,0] -> (1, 1, 1, 1).
def confusion_counts(y_true, y_pred):
    tp = 0;
    fp = 0;
    fn = 0;
    tn = 0;
    for i in range(len(y_pred)):
        if y_pred[i] == 1 and y_true[i] == 1:
            tp += 1
        elif y_pred[i] == 1 and y_true[i] == 0:
            fp += 1
        elif y_pred[i] == 0 and y_true[i] == 1:
            fn += 1
        else:
            tn += 1
    print(y_true, y_pred)
    print(tp, fp, fn, tn)
    return tp, fp, fn, tn 


# YOUR TURN (11): precision and recall from those counts.
# Goal: return (precision, recall). precision = tp / (tp + fp): of the emails I called spam,
#       how many really were? recall = tp / (tp + fn): of the real spam, how much did I catch?
# Hint: if a denominator is 0, return 0.0 for that number.
# Expected: tp=8, fp=2, fn=4 -> (0.8, 0.6667).
def precision_recall(tp, fp, fn):
    precision = tp / (tp + fp) 
    recall = tp / (tp + fn)
    return(precision, recall)


# YOUR TURN (12): choose how sure the model must be before it says "spam".
# Goal: return 1 where p >= threshold else 0 (an int array).
# Hint: (p >= threshold).astype(int). A higher threshold means fewer false positives
#       but more spam slips through. Run src/run_all.py to see the trade-off chart.
# Expected: p=[0.2, 0.6, 0.9], threshold=0.5 -> [0, 1, 1]; threshold=0.8 -> [0, 0, 1].
def predict_with_threshold(p, threshold=0.5):
    todo(12, "(p >= threshold).astype(int)")


# --- Switch to the solutions when USE_SOLUTIONS=1 (used by the checker, not by you) ---
if USE_SOLUTIONS:
    sys.path.insert(0, str(ROOT))
    from solutions import your_turn_solutions as _sol

    for _name in ("count_spam spam_fraction majority_baseline_accuracy standardize sigmoid "
                  "predict_proba log_loss gradient update_params confusion_counts "
                  "precision_recall predict_with_threshold").split():
        globals()[_name] = getattr(_sol, _name)
