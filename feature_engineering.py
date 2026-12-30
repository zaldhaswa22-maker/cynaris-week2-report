<<<<<<< HEAD
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

df = pd.DataFrame({"city": ["Delhi", "Mumbai", "BLR"], "edu": ["HS", "BS", "MS"], "y": ["No", "Yes", "Yes"]})
print("LE:", LabelEncoder().fit_transform(df["y"]))
print("OE:", OrdinalEncoder(categories=[["HS", "BS", "MS"]]).fit_transform(df[["edu"]]).ravel())
print("OHE:", OneHotEncoder(sparse_output=False).fit_transform(df[["city"]]).shape)

d = np.array([[10], [12], [15], [14], [13], [500]])
scaled = [d, *(sc().fit_transform(d) for sc in (StandardScaler, MinMaxScaler, RobustScaler))]
fig, ax = plt.subplots(1, 4, figsize=(9, 2))
[a.hist(v, bins=5) or a.set_title(t) for a, v, t in zip(ax, scaled, ["Raw", "Std", "MinMax", "Robust"])]
plt.savefig("plots.png")

# Fallback for SelectKBest(f_classif, k=5) using NumPy ANOVA F-score
rng = np.random.default_rng(42)
X = rng.normal(size=(100, 10))
y = rng.integers(0, 2, size=100)
X[y == 1, :5] += 1.5

f_scores = []
for j in range(X.shape[1]):
    g0, g1 = X[y == 0, j], X[y == 1, j]
    ss_between = len(g0) * (g0.mean() - X[:, j].mean()) ** 2 + len(g1) * (g1.mean() - X[:, j].mean()) ** 2
    ss_within = ((g0 - g0.mean()) ** 2).sum() + ((g1 - g1.mean()) ** 2).sum()
    f_scores.append((ss_between / 1) / (ss_within / (len(y) - 2)))

top5 = np.argsort(f_scores)[-5:][::-1]
=======
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

df = pd.DataFrame({"city": ["Delhi", "Mumbai", "BLR"], "edu": ["HS", "BS", "MS"], "y": ["No", "Yes", "Yes"]})
print("LE:", LabelEncoder().fit_transform(df["y"]))
print("OE:", OrdinalEncoder(categories=[["HS", "BS", "MS"]]).fit_transform(df[["edu"]]).ravel())
print("OHE:", OneHotEncoder(sparse_output=False).fit_transform(df[["city"]]).shape)

d = np.array([[10], [12], [15], [14], [13], [500]])
scaled = [d, *(sc().fit_transform(d) for sc in (StandardScaler, MinMaxScaler, RobustScaler))]
fig, ax = plt.subplots(1, 4, figsize=(9, 2))
[a.hist(v, bins=5) or a.set_title(t) for a, v, t in zip(ax, scaled, ["Raw", "Std", "MinMax", "Robust"])]
plt.savefig("plots.png")

# Fallback for SelectKBest(f_classif, k=5) using NumPy ANOVA F-score
rng = np.random.default_rng(42)
X = rng.normal(size=(100, 10))
y = rng.integers(0, 2, size=100)
X[y == 1, :5] += 1.5

f_scores = []
for j in range(X.shape[1]):
    g0, g1 = X[y == 0, j], X[y == 1, j]
    ss_between = len(g0) * (g0.mean() - X[:, j].mean()) ** 2 + len(g1) * (g1.mean() - X[:, j].mean()) ** 2
    ss_within = ((g0 - g0.mean()) ** 2).sum() + ((g1 - g1.mean()) ** 2).sum()
    f_scores.append((ss_between / 1) / (ss_within / (len(y) - 2)))

top5 = np.argsort(f_scores)[-5:][::-1]
>>>>>>> ddc3f0c (feat: feature engineering — encoding and scaling)
print("Top 5 (NumPy F-score fallback):", np.sort(top5))