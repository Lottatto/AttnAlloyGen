"""Check the default offline run against bundled references without Source Data."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
out = root / "results"
ref = root / "examples"


def compare(path, keys, columns, size, tol):
    run = pd.read_csv(out / path)
    expected = pd.read_csv(ref / Path(path).name)
    if len(run) != size or run.duplicated(keys).any():
        raise ValueError(f"Unexpected row count or duplicate keys in {path}")
    a, b = [d.set_index(keys).sort_index() for d in (run, expected)]
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_allclose(a[columns], b[columns], atol=tol, rtol=0, equal_nan=False)
    print(f"PASS {path} ({size} rows)")


if __name__ == "__main__":
    compare("checkpoint_scores.csv", ["name"], ["n_train", "r2", "rmse"], 5, 1e-5)
    compare("shap/shap_importance.csv", ["Feature"], ["Mean_Abs_SHAP"], 13, 1e-5)
    compare("seed_8192/attention_maps/attn_values_seed8192.csv",
            ["element", "text_feature"], ["attn_mean"], 80, 1e-6)
    pool = pd.read_excel(out / "acquisition.xlsx")
    if len(pool) != 10 or not np.isfinite(pool[["raw_mm_yr", "mean_raw", "sigma",
                                                "expected_improvement"]]).all().all():
        raise ValueError("Expected ten candidates with finite scores")
    np.testing.assert_allclose(pool.clipped_mm_yr, pool.raw_mm_yr.clip(lower=0))
    np.testing.assert_allclose(pool.filter(regex="_wt%$").sum(axis=1), 100, atol=1e-4)
    np.testing.assert_allclose(pool.lower_bound, pool.mean_raw - pool.sigma, atol=1e-6)
    print("PASS ten candidates, mass fractions, clipping and acquisition bounds")
