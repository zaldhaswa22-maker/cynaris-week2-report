import numpy as np
import pandas as pd
from week2day5 import preprocess


def test_preprocess():
    df = pd.DataFrame({
        "age": [25.0, np.nan, 40.0, 35.0, 50.0, 29.0],
        "city": ["blr", "mum", None, "blr", "del", "mum"],
        "target": [0, 1, 0, 1, 1, 0],
    })
    X_tr, X_te, y_tr, y_te = preprocess(df, "target")
    assert not np.isnan(X_tr).any()
    assert not np.isnan(X_te).any()
    assert X_tr.shape[1] == X_te.shape[1]
    assert len(y_tr) == len(X_tr) and len(y_te) == len(X_te)


if __name__ == "__main__":
    test_preprocess()
    print("OK")