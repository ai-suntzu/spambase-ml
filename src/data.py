"""Load the UCI Spambase data (downloads it once into data/ if missing)."""
import re
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "https://archive.ics.uci.edu/static/public/94/spambase.zip"


def _download():
    DATA.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL) as r:
        zipfile.ZipFile(BytesIO(r.read())).extractall(DATA)


def load_spambase():
    """Return a DataFrame: 57 feature columns + 'is_spam' (1 = spam, 0 = not spam)."""
    if not (DATA / "spambase.data").exists():
        _download()
    names = re.findall(r"^(\w[^:\s]*):\s+continuous", (DATA / "spambase.names").read_text(), re.M)
    return pd.read_csv(DATA / "spambase.data", header=None, names=names + ["is_spam"])


def split(df, seed=42):
    """80/20 train/test split. stratify keeps the spam share equal in both parts."""
    X = df.drop(columns="is_spam").to_numpy(dtype=float)
    y = df["is_spam"].to_numpy(dtype=int)
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
