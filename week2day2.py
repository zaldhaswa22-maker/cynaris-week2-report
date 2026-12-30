import numpy as np
import pandas as pd


def smote(X, y, k=5, seed=42):
    rng = np.random.default_rng(seed)
    vals, cnts = np.unique(y, return_counts=True)
    maj_c, maj_n = vals[cnts.argmax()], cnts.max()
    Xo, yo = [X], [y]
    for c, n in zip(vals, cnts):
        need = maj_n - n
        if c == maj_c or need <= 0:
            continue
        pts = X[y == c]
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(d, np.inf)
        nbrs = np.argsort(d, axis=1)[:, : min(k, len(pts) - 1)]
        i = rng.integers(0, len(pts), need)
        j = nbrs[i, rng.integers(0, nbrs.shape[1], need)]
        Xo.append(pts[i] + rng.random((need, 1)) * (pts[j] - pts[i]))
        yo.append(np.full(need, c))
    return np.vstack(Xo), np.concatenate(yo)


def fit_lr(X, y, lr=0.1, steps=400):
    Xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
        w -= lr * (Xb.T @ (p - y)) / len(y)
    return w


def pred_lr(X, w):
    return (1.0 / (1.0 + np.exp(-np.clip(np.c_[np.ones(len(X)), X] @ w, -30, 30))) >= 0.5).astype(int)


def metrics(yt, yp):
    tp = ((yt == 1) & (yp == 1)).sum()
    rec = tp / (yt == 1).sum() if (yt == 1).sum() else 0.0
    prec = tp / (yp == 1).sum() if (yp == 1).sum() else 0.0
    return rec, prec


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        np.vstack([rng.normal(-0.3, 1.2, (540, 4)), rng.normal(0.5, 1.2, (60, 4))]),
        columns=["f0", "f1", "f2", "f3"],
    )
    df["target"] = np.array([0] * 540 + [1] * 60)

    idx = rng.permutation(len(df))
    s = int(0.8 * len(df))
    X_tr, y_tr = df.iloc[idx[:s], :-1].to_numpy(), df.iloc[idx[:s], -1].to_numpy()
    X_te, y_te = df.iloc[idx[s:], :-1].to_numpy(), df.iloc[idx[s:], -1].to_numpy()

    for tag, (X, y) in [("Raw", (X_tr, y_tr)), ("SMOTE", smote(X_tr, y_tr))]:
        r, p = metrics(y_te, pred_lr(X_te, fit_lr(X, y)))
        print(f"{tag:5s} -> recall={r:.2f} precision={p:.2f}")