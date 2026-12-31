import numpy as np
import pandas as pd


def preprocess(df: pd.DataFrame, target: str, test_size: float = 0.2, seed: int = 42):
    X = df.drop(columns=[target]).copy()
    y = df[target].to_numpy()

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_test = max(1, int(round(len(df) * test_size)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    parts_tr, parts_te = [], []

    if num_cols:
        med = X_tr[num_cols].median()
        tr_num = X_tr[num_cols].fillna(med)
        te_num = X_te[num_cols].fillna(med)
        mean = tr_num.mean()
        std = tr_num.std(ddof=0).replace(0, 1.0)
        parts_tr.append(((tr_num - mean) / std).to_numpy(dtype=float))
        parts_te.append(((te_num - mean) / std).to_numpy(dtype=float))

    if cat_cols:
        tr_cat = X_tr[cat_cols].fillna("missing").astype(str)
        te_cat = X_te[cat_cols].fillna("missing").astype(str)
        tr_ohe = pd.get_dummies(tr_cat, columns=cat_cols, dtype=float)
        te_ohe = pd.get_dummies(te_cat, columns=cat_cols, dtype=float).reindex(
            columns=tr_ohe.columns, fill_value=0.0
        )
        parts_tr.append(tr_ohe.to_numpy(dtype=float))
        parts_te.append(te_ohe.to_numpy(dtype=float))

    X_tr_out = np.hstack(parts_tr) if parts_tr else np.empty((len(X_tr), 0))
    X_te_out = np.hstack(parts_te) if parts_te else np.empty((len(X_te), 0))
    return X_tr_out, X_te_out, y_tr, y_te


if __name__ == "__main__":
    data = pd.DataFrame({
        "age": [25.0, np.nan, 40.0, 35.0, 50.0, 29.0],
        "city": ["blr", "mum", None, "blr", "del", "mum"],
        "target": [0, 1, 0, 1, 1, 0],
    })
    X_tr, X_te, y_tr, y_te = preprocess(data, "target")
    print("Shapes:", X_tr.shape, X_te.shape, y_tr.shape, y_te.shape)