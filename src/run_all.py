"""Run the whole project: python src/run_all.py
Writes charts/*.png and metrics.json. Stops with a friendly message at the first empty blank
(set USE_SOLUTIONS=1 to run with the answers)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import blanks as b
from data import load_spambase, split
from models import scores, train_forest, train_from_scratch, train_sklearn

ROOT = Path(__file__).resolve().parent.parent
CH = ROOT / "charts"
CH.mkdir(exist_ok=True)


def main():
    df = load_spambase()
    print(f"{len(df)} emails, {df.shape[1] - 1} features")
    X_tr, X_te, y_tr, y_te = split(df)

    # 1. explore
    print(f"spam count: {b.count_spam(df['is_spam'].to_numpy())}  "
          f"spam fraction: {b.spam_fraction(df['is_spam'].to_numpy()):.3f}")
    top = df.groupby("is_spam").mean().T
    top = top[~top.index.str.startswith("capital_run")]  # these run in the hundreds and hide every word
    diff = (top[1] - top[0]).sort_values().tail(10)
    plt.figure(figsize=(8, 4.5)); diff.plot.barh(color="#c0392b")
    plt.title("Words and characters most over-used in spam")
    plt.xlabel("spam mean minus not-spam mean (% of words; capital-letter counts left out)"); plt.tight_layout()
    plt.savefig(CH / "01_top_spam_features.png", dpi=120); plt.close()

    results = {}
    # 2. baseline
    base = b.majority_baseline_accuracy(y_tr, y_te)
    results["baseline_majority"] = {"accuracy": base}
    print(f"baseline accuracy: {base:.4f}")

    # 3. from scratch
    Xs_tr, Xs_te = b.standardize(X_tr, X_te)
    w, bias, losses = train_from_scratch(Xs_tr, y_tr)
    plt.figure(figsize=(6, 4)); plt.plot(losses)
    plt.title("Gradient descent: loss goes down"); plt.xlabel("step"); plt.ylabel("log loss")
    plt.tight_layout(); plt.savefig(CH / "02_loss_curve.png", dpi=120); plt.close()
    p_scratch = b.predict_proba(Xs_te, w, bias)
    results["logreg_from_scratch"] = scores(y_te, b.predict_with_threshold(p_scratch))

    # 4. scikit-learn logistic regression (same standardized data)
    sk = train_sklearn(Xs_tr, y_tr)
    p_sk = sk.predict_proba(Xs_te)[:, 1]
    results["logreg_sklearn"] = scores(y_te, b.predict_with_threshold(p_sk))

    # 5. random forest
    rf = train_forest(X_tr, y_tr)
    p_rf = rf.predict_proba(X_te)[:, 1]
    results["random_forest"] = scores(y_te, b.predict_with_threshold(p_rf))

    # charts: confusion matrices, model comparison, threshold trade-off
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (name, key) in zip(axes, [("From scratch", "logreg_from_scratch"),
                                      ("sklearn LogReg", "logreg_sklearn"),
                                      ("Random forest", "random_forest")]):
        r = results[key]
        ax.imshow([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], cmap="Blues")
        for i, row in enumerate([[r["tn"], r["fp"]], [r["fn"], r["tp"]]]):
            for j, v in enumerate(row):
                ax.text(j, i, v, ha="center", va="center", fontsize=14)
        ax.set_xticks([0, 1], ["said ham", "said spam"]); ax.set_yticks([0, 1], ["is ham", "is spam"])
        ax.set_title(name)
    plt.tight_layout(); plt.savefig(CH / "03_confusion_matrices.png", dpi=120); plt.close()

    names = ["baseline_majority", "logreg_from_scratch", "logreg_sklearn", "random_forest"]
    plt.figure(figsize=(7, 4))
    plt.bar(names, [results[n]["accuracy"] for n in names], color=["#999", "#2980b9", "#27ae60", "#8e44ad"])
    plt.ylim(0.5, 1); plt.ylabel("accuracy"); plt.xticks(rotation=15); plt.title("Test accuracy")
    plt.tight_layout(); plt.savefig(CH / "04_model_comparison.png", dpi=120); plt.close()

    ths = np.linspace(0.1, 0.95, 18)
    prs = [b.precision_recall(*b.confusion_counts(y_te, b.predict_with_threshold(p_rf, t))[:3]) for t in ths]
    plt.figure(figsize=(6, 4))
    plt.plot(ths, [p for p, _ in prs], label="precision (fewer good emails lost)")
    plt.plot(ths, [r for _, r in prs], label="recall (more spam caught)")
    plt.xlabel("threshold"); plt.legend(); plt.title("Random forest: the threshold trade-off")
    plt.tight_layout(); plt.savefig(CH / "05_threshold_tradeoff.png", dpi=120); plt.close()

    # top features of the forest
    names_f = df.drop(columns="is_spam").columns
    imp = sorted(zip(rf.feature_importances_, names_f))[-10:]
    plt.figure(figsize=(7, 4)); plt.barh([n for _, n in imp], [v for v, _ in imp], color="#8e44ad")
    plt.title("Random forest: 10 most important features"); plt.tight_layout()
    plt.savefig(CH / "06_forest_importance.png", dpi=120); plt.close()

    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"{'model':22}{'acc':>8}{'prec':>8}{'recall':>8}{'f1':>8}{'FP':>5}")
    for n in names[1:]:
        r = results[n]
        print(f"{n:22}{r['accuracy']:8.4f}{r['precision']:8.4f}{r['recall']:8.4f}{r['f1']:8.4f}{r['fp']:5d}")
    print("charts saved in charts/, metrics in metrics.json")


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as e:
        print(f"\nStopped, a blank is not filled yet:\n  {e}")
        print("Open src/blanks.py, fill it in, run python src/check_blanks.py, then run this again.")
        sys.exit(2)
