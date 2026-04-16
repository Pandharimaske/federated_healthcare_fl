"""
data_pipeline.py
-----------------
Downloads UCI Heart Disease (Cleveland subset), preprocesses it,
and splits it into N hospital shards in two modes:
  - IID   : random stratified split
  - non-IID: split ordered by a demographic feature (age bucket)
             to simulate distributional drift across hospitals
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── constants ─────────────────────────────────────────────────────────────────
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal", "target",
]

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_CSV  = os.path.join(DATA_DIR, "heart_cleveland_raw.csv")
PROC_CSV = os.path.join(DATA_DIR, "heart_cleveland_processed.csv")

N_HOSPITALS   = 4
TEST_SIZE     = 0.20
RANDOM_STATE  = 42


# ── helpers ───────────────────────────────────────────────────────────────────

def download_data() -> pd.DataFrame:
    """Download the Cleveland dataset if not cached, return raw DataFrame."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(RAW_CSV):
        print("[data] Downloading UCI Heart Disease …")
        import requests
        r = requests.get(DATA_URL, timeout=30)
        r.raise_for_status()
        with open(RAW_CSV, "w") as f:
            f.write(r.text)
        print(f"[data] Saved → {RAW_CSV}")
    else:
        print(f"[data] Using cached file: {RAW_CSV}")

    df = pd.read_csv(RAW_CSV, header=None, names=COLUMNS, na_values="?")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Drop rows with missing values (only ~6 rows affected).
    - Binarise target: 0 = no disease, 1 = disease.
    - All features remain numeric (already encoded in Cleveland set).
    """
    df = df.dropna().copy()
    df["target"] = (df["target"] > 0).astype(int)
    df.to_csv(PROC_CSV, index=False)
    print(f"[data] Processed: {len(df)} rows, target balance = "
          f"{df['target'].value_counts().to_dict()}")
    return df


def split_iid(
    X: np.ndarray,
    y: np.ndarray,
    n: int = N_HOSPITALS,
    seed: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Random stratified split into n equal shards.
    Returns list of (X_shard, y_shard) tuples.
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y))
    rng.shuffle(indices)
    shards = np.array_split(indices, n)
    return [(X[s], y[s]) for s in shards]


def split_non_iid(
    df_proc: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    n: int = N_HOSPITALS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Sort by age bucket so younger patients dominate hospital-1
    and older patients dominate hospital-n, creating realistic
    non-IID distribution shift.
    """
    age_rank = df_proc["age"].rank(method="first").astype(int).values - 1
    sorted_idx = np.argsort(age_rank)
    shards = np.array_split(sorted_idx, n)
    return [(X[s], y[s]) for s in shards]


# ── public API ────────────────────────────────────────────────────────────────

def load_and_prepare(
    n_hospitals: int = N_HOSPITALS,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Full pipeline. Returns a dict with keys:
      X_train_full, X_test, y_train_full, y_test  ← for centralized baseline
      iid_shards    : list of (X, y) per hospital  ← IID federated
      noniid_shards : list of (X, y) per hospital  ← non-IID federated
      scaler        : fitted StandardScaler
      feature_names : list[str]
    """
    df = download_data()
    df = preprocess(df)

    feature_cols = [c for c in COLUMNS if c != "target"]
    X_raw = df[feature_cols].values
    y     = df["target"].values

    # global train / test split (stratified)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_raw, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # fit scaler on global train set
    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    X_test        = scaler.transform(X_test)

    # refit on full processed df for shard splitting
    X_all_scaled = scaler.transform(X_raw)

    # IID shards  (use only training indices to avoid test leakage)
    train_idx = np.where(
        np.isin(np.arange(len(y)), np.where(
            np.isin(X_raw, scaler.inverse_transform(X_train_full)).all(axis=1)
        )[0])
    )[0]
    # simpler: re-derive train indices via random_state
    all_idx = np.arange(len(y))
    rng = np.random.default_rng(random_state)
    rng.shuffle(all_idx)
    n_test  = int(len(y) * test_size)
    train_idx_arr = all_idx[n_test:]
    # use sklearn split indices
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size,
                                  random_state=random_state)
    tr_i, te_i = next(sss.split(X_raw, y))

    X_tr_s = X_all_scaled[tr_i]
    y_tr   = y[tr_i]

    iid_shards    = split_iid(X_tr_s, y_tr, n=n_hospitals, seed=random_state)
    noniid_shards = split_non_iid(
        df.iloc[tr_i].reset_index(drop=True), X_tr_s, y_tr, n=n_hospitals
    )

    print(f"\n[data] IID shard sizes    : {[len(s[1]) for s in iid_shards]}")
    print(f"[data] Non-IID shard sizes: {[len(s[1]) for s in noniid_shards]}")
    print(f"[data] Global test set    : {len(y_test)} samples\n")

    return dict(
        X_train_full=X_train_full,
        X_test=X_test,
        y_train_full=y_train_full,
        y_test=y_test,
        iid_shards=iid_shards,
        noniid_shards=noniid_shards,
        scaler=scaler,
        feature_names=feature_cols,
    )


if __name__ == "__main__":
    data = load_and_prepare()
    print("Pipeline OK.")
