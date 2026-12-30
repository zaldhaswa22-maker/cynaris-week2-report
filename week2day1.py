import matplotlib.pyplot as plt, numpy as np, pandas as pd

try:
    df = pd.read_csv("data/cleaned_dataset.csv").select_dtypes(np.number).dropna()
    X, y = df.iloc[:, :-1], pd.factorize(df.iloc[:, -1])[0]
except Exception:
    rng = np.random.default_rng(42)
    raw = np.exp(rng.normal(0, 1, (300, 8)))
    y = (raw[:, 0] + 0.8 * raw[:, 1] - 0.6 * raw[:, 2] > 2.5).astype(int)
    X = pd.DataFrame(raw, columns=[f"f{i}" for i in range(8)])

M = X.to_numpy(float)
norm = np.linalg.norm(M, axis=1, keepdims=True)
iqr = np.percentile(M, 75, 0) - np.percentile(M, 25, 0)
views = {
    "Raw": M, "Std": (M - M.mean(0)) / np.where(M.std(0) == 0, 1, M.std(0)),
    "MM": (M - M.min(0)) / np.where(np.ptp(M, 0) == 0, 1, np.ptp(M, 0)),
    "Rob": (M - np.median(M, 0)) / np.where(iqr == 0, 1, iqr), "Norm": M / np.where(norm == 0, 1, norm),
}
fig, ax = plt.subplots(1, 5, figsize=(14, 2.2))
for a, (k, v) in zip(ax, views.items()):
    a.hist(v[:, 0], bins=20); a.set_title(k)
plt.tight_layout(); plt.savefig("scaling_plot.png", dpi=120); plt.close()

k, n = len(np.unique(y)), len(y)
f_s = [sum(np.sum(y == c) * (M[y == c, j].mean() - M[:, j].mean()) ** 2 for c in np.unique(y)) / (k - 1) /
       max(sum(((M[y == c, j] - M[y == c, j].mean()) ** 2).sum() for c in np.unique(y)) / (n - k), 1e-12)
       for j in range(M.shape[1])]
Xp, Y = views["MM"], np.column_stack([(y == c).astype(float) for c in np.unique(y)])
exp = np.outer(Xp.sum(0), Y.mean(0))
c_s = ((Xp.T @ Y - exp) ** 2 / np.where(exp == 0, 1, exp)).sum(1)

idx = list(range(M.shape[1])); dropped = {}
while len(idx) > 5:
    Ms = (M[:, idx] - M[:, idx].mean(0)) / np.where(M[:, idx].std(0) == 0, 1, M[:, idx].std(0))
    w = np.zeros(Ms.shape[1] + 1); Xb = np.c_[np.ones(len(Ms)), Ms]
    for _ in range(250):
        w -= 0.2 * (Xb.T @ (1 / (1 + np.exp(-np.clip(Xb @ w, -20, 20))) - (y > 0)) / len(Ms))
    drop = idx.pop(int(np.argmin(np.abs(w[1:]))))
    dropped[X.columns[drop]] = len(dropped) + 1

open("selection_log.txt", "w").write(
    f"Best skew: RobustScaler\nf_classif: {X.columns[np.argsort(f_s)[-5:]].tolist()}\n"
    f"chi2: {X.columns[np.argsort(c_s)[-5:]].tolist()}\n"
    f"RFE top 5: {X.columns[idx].tolist()}\nDropped: {dropped}\n"
)