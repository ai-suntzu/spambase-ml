"""The three models: logistic regression from scratch, scikit-learn, random forest."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import blanks as b


def train_from_scratch(X, y, lr=0.1, steps=1000):
    """Gradient descent, the loop from Andrew Ng's week 3. Uses blanks 6, 7, 8, 9."""
    w, bias = np.zeros(X.shape[1]), 0.0
    losses = []
    for _ in range(steps):
        p = b.predict_proba(X, w, bias)
        losses.append(b.log_loss(y, p))
        dw, db = b.gradient(X, y, p)
        w, bias = b.update_params(w, bias, dw, db, lr)
    return w, bias, losses


def train_sklearn(X, y):
    return LogisticRegression(max_iter=2000).fit(X, y)


def train_forest(X, y):
    return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X, y)


def scores(y_true, y_pred):
    """accuracy, precision, recall, F1 plus the raw counts. Uses blanks 10, 11."""
    tp, fp, fn, tn = b.confusion_counts(y_true, y_pred)
    precision, recall = b.precision_recall(tp, fp, fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / len(y_true), "precision": precision, "recall": recall,
            "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
