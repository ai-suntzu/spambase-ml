"""Self-check for the YOUR TURN blanks. Run:  python src/check_blanks.py
Prints TODO (still empty), PASS or FAIL for each. Exit code 1 unless all 12 PASS."""
import sys

import numpy as np

import blanks as b


def close(a, e):
    return np.allclose(a, e, atol=1e-3)


rng = np.random.default_rng(0)
X = rng.normal(size=(6, 3))
y = np.array([1, 0, 1, 1, 0, 0])
w = rng.normal(size=3)
Xs_tr, Xs_te = rng.normal(5, 3, (50, 4)), rng.normal(5, 3, (10, 4))

# slow loop version of the gradient, to compare with yours
p0 = 1 / (1 + np.exp(-(X @ w + 0.3)))
dw0 = np.zeros(3)
for i in range(6):
    dw0 += (p0[i] - y[i]) * X[i] / 6
db0 = (p0 - y).mean()

tests = [
    (1, lambda: b.count_spam(np.array([1, 0, 1, 1])) == 3),
    (2, lambda: close(b.spam_fraction(np.array([1, 0, 1, 1])), 0.75)),
    (3, lambda: close(b.majority_baseline_accuracy(np.array([0, 0, 1]), np.array([0, 1, 0, 0])), 0.75)),
    (4, lambda: close(b.standardize(Xs_tr, Xs_te)[0].mean(), 0) and close(b.standardize(Xs_tr, Xs_te)[0].std(), 1)),
    (5, lambda: close(b.sigmoid(np.array([0.0, 10.0, -10.0])), [0.5, 0.99995, 0.00005])),
    (6, lambda: close(b.predict_proba(X, np.zeros(3), 0.0), 0.5)),
    (7, lambda: close(b.log_loss(y, np.full(6, 0.5)), 0.6931)),
    (8, lambda: close(b.gradient(X, y, p0)[0], dw0) and close(b.gradient(X, y, p0)[1], db0)),
    (9, lambda: close(b.update_params(1.0, 2.0, 0.5, 1.0, 0.1), (0.95, 1.9))),
    (10, lambda: tuple(b.confusion_counts([1, 1, 0, 0], [1, 0, 1, 0])) == (1, 1, 1, 1)),
    (11, lambda: close(b.precision_recall(8, 2, 4), (0.8, 0.6667))),
    (12, lambda: list(b.predict_with_threshold(np.array([0.2, 0.6, 0.9]), 0.8)) == [0, 0, 1]),
]
bad = todo = 0
for n, t in tests:
    try:
        ok = bool(t())
        print(f"YOUR TURN ({n}): {'PASS' if ok else 'FAIL - it runs, but the answer is wrong'}")
        bad += not ok
    except NotImplementedError:
        print(f"YOUR TURN ({n}): TODO")
        todo += 1
    except Exception as e:
        print(f"YOUR TURN ({n}): FAIL - {type(e).__name__}: {e}")
        bad += 1
print(f"\n{len(tests) - bad - todo} of {len(tests)} PASS, {bad} FAIL, {todo} still TODO")
sys.exit(1 if bad or todo else 0)
