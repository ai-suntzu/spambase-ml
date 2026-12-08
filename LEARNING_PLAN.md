# Learning plan: Python through the Spambase project

Six sessions of 30 to 45 minutes. Work in the project folder with the venv active (steps in README.md). The goal is not to write everything alone. It is to read Python, run it, spot what is wrong, and direct an AI precisely. Each session: you type the blank yourself, the AI does the rest.

Before you start, run `python src/check_blanks.py`. All 12 should say TODO.

---

## Session 1: Run it and meet the data (blanks 1, 2)

- **Concept:** a script, a numpy array, a DataFrame, counting with `np.sum` and `len`.
- **Ask Claude:** "Run `python src/run_all.py` with USE_SOLUTIONS=1 and walk me through each line of the output. Explain what `df.head()` and `y.mean()` tell me. Do not fill my blanks."
- **You type:** blanks 1 and 2 in `src/blanks.py`. Run `python src/check_blanks.py` until both say PASS.
- **Self-check:**
  1. What does one row of the data represent, and what does `is_spam` = 1 mean?
  2. Why is `np.sum(y)` the number of spam emails when `y` holds only 0s and 1s?
  3. What would `len(y)` give for the full data? (4601)

## Session 2: The dumb baseline and the train/test split (blank 3)

- **Concept:** why we hide a test set; majority-class baseline; `random_state` makes results repeatable.
- **Ask Claude:** "Explain train_test_split and stratify with a school-exam analogy. Then show me what happens to the baseline if I change random_state."
- **You type:** blank 3.
- **Self-check:**
  1. Why can't we judge a model on the emails it trained on?
  2. A baseline scores 0.606. What does a model scoring 0.61 tell you?
  3. What does stratify keep equal between train and test?

## Session 3: Scaling and the sigmoid (blanks 4, 5, 6)

- **Concept:** standardizing (mean 0, spread 1), data leakage, the sigmoid, "linear score into a probability" (Ng week 3).
- **Ask Claude:** "Plot sigmoid(z) from -10 to 10 and explain in plain words why it turns any number into a probability. Show me what X @ w + b means with a 3-email example."
- **You type:** blanks 4, 5, 6.
- **Self-check:**
  1. Why do we compute the mean and std from the training data only?
  2. What is sigmoid(0), and what does it mean for a spam probability?
  3. In `X @ w + b`, what are the shapes of X, w and the result?

## Session 4: Loss and gradient descent (blanks 7, 8, 9)

- **Concept:** the loss measures how wrong we are; the gradient says which way is downhill; the update takes a small step (Ng week 3).
- **Ask Claude:** "Run the training loop and plot the loss. Then change the learning rate to 0.001 and to 5 and explain what I see in each chart."
- **You type:** blanks 7, 8, 9. Then run `python src/run_all.py`. It saves `charts/02_loss_curve.png` and then stops at blank 10 with a "Stopped" message. That is expected, open the chart.
- **Self-check:**
  1. What does a loss of 0.693 mean, and why is it the starting value?
  2. Why do we subtract the gradient instead of adding it?
  3. What goes wrong when the learning rate is too big?

## Session 5: Judging a model honestly (blanks 10, 11)

- **Concept:** confusion matrix, precision, recall, F1, why false positives hurt for spam.
- **Ask Claude:** "Take my confusion_counts output for the random forest and explain each of the four numbers as real emails. Which one would annoy a customer most?"
- **You type:** blanks 10 and 11.
- **Self-check:**
  1. Which is worse for an email filter, a false positive or a false negative, and why?
  2. If a model flags only 10 emails and all 10 are spam, which of precision and recall is high, and which is probably low?
  3. Why can accuracy be 95% and still be a bad filter?

## Session 6: Thresholds, scikit-learn and the forest (blank 12)

- **Concept:** the 0.5 cut-off is a choice; scikit-learn does the same math in one line; a random forest is many trees voting.
- **Ask Claude:** "Compare my from-scratch results with scikit-learn's. Why are they close but not identical? Then explain what a decision tree is with a 20-questions analogy."
- **You type:** blank 12, then change the threshold to 0.9 in a notebook cell and read the new numbers.
- **Self-check:**
  1. What happens to precision and recall when the threshold goes up?
  2. Why do our own model and scikit-learn's give nearly the same accuracy?
  3. Name one reason a forest can beat logistic regression on this data.

---

## Finish line

Run `python src/check_blanks.py`: all 12 PASS. Then run `python src/run_all.py` without the solutions flag; it finishes with no stop message. Write three sentences in README "What I learned" in your own words.

## Optional

Ask Claude to add one feature at a time (a second tree model, a different split seed), and have it explain every change before it makes it. You decide which stay.
