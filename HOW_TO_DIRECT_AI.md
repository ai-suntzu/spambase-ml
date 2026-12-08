# How to direct an AI on Python

## Run a script

1. Open a terminal in the project folder (in File Explorer, click the address bar, type `powershell`, Enter).
2. Activate the venv: `.venv\Scripts\activate`. The prompt now starts with `(.venv)`.
3. Run: `python src/run_all.py`. Success looks like a table of results and "charts saved". To use the answers, type `set USE_SOLUTIONS=1` first (PowerShell: `$env:USE_SOLUTIONS = "1"`).
4. `python` runs one file and stops. In a notebook, Shift+Enter runs one cell.

## Good prompts

- **Name the file and the goal.** "In src/models.py, explain train_from_scratch line by line" beats "explain my code".
- **Say what you already tried.** "I wrote blank 5, check_blanks says FAIL, here is my code and the message."
- **Ask for the why before the fix.** "Do not fix it yet. Tell me what is wrong and why."
- **Set a limit.** "Change only blank 8. Touch no other file."
- **Ask it to prove it.** "Run the checker and show me the output before you say it works."
- **Ask for the hint, not the answer, when learning.** "Give me a hint for blank 9, not the code."
- **Ask for an analogy when stuck.** "Explain the gradient like I'm walking down a hill in fog."

## Read an error

Read from the bottom. The last line is what went wrong; the lines above show where.

```
Traceback (most recent call last):
  File "src/run_all.py", line 40, in main        <- where it was called from
  File "src/blanks.py", line 42, in count_spam    <- the place it broke
NotImplementedError: YOUR TURN (1) is still empty...   <- what went wrong
```

Common ones:

- `NotImplementedError`: a blank you have not filled yet. Expected here.
- `NameError: name 'x' is not defined`: a typo, or the variable was never created.
- `TypeError` or `ValueError: shapes not aligned`: numbers of the wrong kind or shape. Ask Claude "print the shape of each variable here".
- `ModuleNotFoundError`: the venv is not active, or `pip install -r requirements.txt` was skipped.
- `IndentationError`: Python cares about spaces at the start of lines; a function body must be indented.

Paste to the AI: the last 5 lines of the error, the file name, and what you changed just before.

## Check what the AI did

- Ask "what did you change and why", then open the file and look at the changed lines.
- Run `python src/check_blanks.py` and `python src/run_all.py` yourself. A result you have run is worth more than one you were told about.
- If an answer sounds too good (accuracy of 1.0), suspect leakage: ask "did any test data reach training?"
