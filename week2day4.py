import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
X_raw = rng.normal(size=(200, 4))
y = (X_raw[:, 0] + 0.8 * X_raw[:, 1] > 0).astype(int)
df = pd.DataFrame(X_raw, columns=[f"f{i}" for i in range(4)])
X = df.to_numpy()

tr, te = [], []
for c in (0, 1):
    idx = rng.permutation(np.flatnonzero(y == c))
    cut = int(0.8 * len(idx))
    tr.extend(idx[:cut])
    te.extend(idx[cut:])

sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def fit(Xa, ya, steps=300, lr=0.1):
    Xb = np.c_[np.ones(len(Xa)), Xa]
    w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        w -= lr * (Xb.T @ (sig(Xb @ w) - ya)) / len(ya)
    return w

cv = []
for f in np.array_split(rng.permutation(tr), 5):
    t = np.setdiff1d(tr, f)
    mu, sd = X[t].mean(0), X[t].std(0) + 1e-8
    w = fit((X[t] - mu) / sd, y[t])
    cv.append(((sig(np.c_[np.ones(len(f)), (X[f] - mu) / sd] @ w) >= 0.5) == y[f]).mean())

mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
w = fit((X[tr] - mu) / sd, y[tr])
acc = ((sig(np.c_[np.ones(len(te)), (X[te] - mu) / sd] @ w) >= 0.5) == y[te]).mean()
print(f"CV: {np.mean(cv):.3f} | Test: {acc:.3f}")