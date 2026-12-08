"""Builds spambase.ipynb (maintainer script, you do not need to run it)."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Spam or not spam? A machine learning project on the UCI Spambase data\n\n"
       "Each row is one email: 57 numbers (how often words like `free` or characters like `!` appear) "
       "and a label (1 = spam). Goal: teach a model to tell them apart.\n\n"
       "**How to use this notebook:** run the cells top to bottom (Shift+Enter). When a cell stops with "
       "*YOUR TURN (n) is still empty*, open `src/blanks.py`, fill blank n, run `python src/check_blanks.py`, "
       "then restart the notebook kernel and run again. See `LEARNING_PLAN.md`."),
    code("import os, sys\n"
         "sys.path.insert(0, '../src' if os.path.isdir('../src') else 'src')\n"
         "# Set to '1' only to see the finished answers (the repo checker does this).\n"
         "os.environ.setdefault('USE_SOLUTIONS', '0')\n"
         "import numpy as np, matplotlib.pyplot as plt\n"
         "import blanks as b\n"
         "from data import load_spambase, split\n"
         "from models import scores, train_forest, train_from_scratch, train_sklearn"),
    md("## 1. Load and explore"),
    code("df = load_spambase()\nprint(df.shape)\ndf.head()"),
    code("y_all = df['is_spam'].to_numpy()\n"
         "print('spam emails:', b.count_spam(y_all))          # blank 1\n"
         "print('spam fraction:', b.spam_fraction(y_all))     # blank 2"),
    code("diff = (df.groupby('is_spam').mean().T)\n"
         "(diff[1] - diff[0]).sort_values().tail(10).plot.barh(color='#c0392b', title='Most over-used in spam');"),
    md("## 2. Split and baseline\nWe hide 20% of the emails (the test set) and only judge the model on those. "
       "The baseline is a model that always guesses the majority class; real models must beat it."),
    code("X_tr, X_te, y_tr, y_te = split(df)\n"
         "print('baseline accuracy:', b.majority_baseline_accuracy(y_tr, y_te))   # blank 3"),
    md("## 3. Logistic regression from scratch (Andrew Ng, week 3)\n"
       "Steps: scale the features (blank 4), turn numbers into probabilities with the sigmoid (blanks 5, 6), "
       "measure error with the log loss (7), find the downhill direction (8) and step (9). Repeat 1000 times."),
    code("Xs_tr, Xs_te = b.standardize(X_tr, X_te)                    # blank 4\n"
         "w, bias, losses = train_from_scratch(Xs_tr, y_tr)\n"
         "plt.plot(losses); plt.xlabel('step'); plt.ylabel('log loss'); plt.title('Loss goes down');"),
    code("p_scratch = b.predict_proba(Xs_te, w, bias)\n"
         "res_scratch = scores(y_te, b.predict_with_threshold(p_scratch))   # blanks 10, 11, 12\n"
         "res_scratch"),
    md("## 4. The same model with scikit-learn, and a random forest\n"
       "scikit-learn does in one line what we just wrote by hand. The random forest is 200 decision trees that vote."),
    code("sk = train_sklearn(Xs_tr, y_tr)\n"
         "rf = train_forest(X_tr, y_tr)\n"
         "res_sk = scores(y_te, b.predict_with_threshold(sk.predict_proba(Xs_te)[:, 1]))\n"
         "p_rf = rf.predict_proba(X_te)[:, 1]\n"
         "res_rf = scores(y_te, b.predict_with_threshold(p_rf))\n"
         "import pandas as pd\n"
         "pd.DataFrame({'from scratch': res_scratch, 'sklearn': res_sk, 'forest': res_rf}).T.round(4)"),
    md("## 5. Why false positives matter\n"
       "A **false positive** is a good email marked as spam: you may never see it (an invoice, a job offer). "
       "A **false negative** is spam in the inbox: annoying but harmless. So for spam, **precision** "
       "(of what I flagged, how much was really spam) matters more than raw accuracy. Raising the threshold "
       "trades recall for precision."),
    code("for t in (0.5, 0.7, 0.9):\n"
         "    r = scores(y_te, b.predict_with_threshold(p_rf, t))\n"
         "    print(f\"threshold {t}: good emails lost = {r['fp']}, spam missed = {r['fn']}, \"\n"
         "          f\"precision {r['precision']:.3f}, recall {r['recall']:.3f}\")"),
    code("r = res_rf\n"
         "plt.imshow([[r['tn'], r['fp']], [r['fn'], r['tp']]], cmap='Blues')\n"
         "for i, row in enumerate([[r['tn'], r['fp']], [r['fn'], r['tp']]]):\n"
         "    for j, v in enumerate(row): plt.text(j, i, v, ha='center', va='center', fontsize=14)\n"
         "plt.xticks([0, 1], ['said ham', 'said spam']); plt.yticks([0, 1], ['is ham', 'is spam']); plt.title('Random forest');"),
]
nb = nbf.v4.new_notebook(cells=cells)
nbf.write(nb, "spambase.ipynb")
