import numpy as np
from week2day2 import smote

X = np.vstack([np.zeros((10, 2)), np.ones((2, 2))])
y = np.array([0] * 10 + [1] * 2)
Xb, yb = smote(X, y, k=1)
assert len(Xb) == len(yb) and (yb == 1).sum() == 10
print("OK")
