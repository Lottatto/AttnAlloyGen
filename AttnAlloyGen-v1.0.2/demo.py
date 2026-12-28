"""CPU example and archived prediction check. Run from any directory."""
import argparse
import os
import random
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import r2_score
from src import year_split_replay as model

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/database_colab_text_new1.xlsx"
WEIGHTS = ROOT / "weights"


def predictor(df, components=False):
    train = df[df.year < 2025]
    cat = model.CATEGORICAL_COLUMNS
    exclude = set(cat + [model.TARGET_COL, model.DOI_COL, "year"])
    cols = [c for c in df if df[c].dtype != "object" and c not in exclude]
    sx = RobustScaler().fit(train[cols].to_numpy(float))
    sy = RobustScaler().fit(train[[model.TARGET_COL]].to_numpy(float))
    # Preserve the category IDs used by the archived checkpoint.
    enc = {c: LabelEncoder().fit(df[c].astype(str)) for c in cat}
    sizes = {c: len(e.classes_) for c, e in enc.items()}
    net = model.CombinedNet(len(cols), sizes, hidden_size=112, dropout_rate=0.12)
    net.load_state_dict(torch.load(WEIGHTS / "model_cutoff2025.pth",
                                   map_location="cpu", weights_only=True))
    net.eval()

    def transform(rows):
        x = sx.transform(rows[cols].to_numpy(float))
        z = np.column_stack([enc[c].transform(rows[c].astype(str)) for c in cat])
        return torch.FloatTensor(x), torch.LongTensor(z)

    if components:
        return net, transform, sy

    @torch.no_grad()
    def predict(rows):
        pred = net(*transform(rows)).numpy()
        return sy.inverse_transform(pred).ravel()
    return predict


def verify(df, predict, out):
    rows = df[df.year >= 2025]
    ref = pd.read_csv(ROOT / "data/predictions.csv")
    assert len(df) == 163 and len(rows) == len(ref) == 29
    assert set(rows[model.DOI_COL]).isdisjoint(df[df.year < 2025][model.DOI_COL])
    np.testing.assert_array_equal(rows[model.DOI_COL].values, ref.doi.values)
    np.testing.assert_array_equal(rows.year.values, ref.year.values)
    np.testing.assert_allclose(rows[model.TARGET_COL].values, ref.y_true, atol=1e-6)
    y = predict(rows)
    err = y - ref.y_true
    ref["recomputed"] = y
    ref["abs_difference"] = abs(y - ref.y_pred)
    ref.to_csv(out / "comparison.csv", index=False)
    print(f"R2={r2_score(ref.y_true,y):.6f} RMSE={np.mean(err**2)**0.5:.6f} "
          f"MAE={abs(err).mean():.6f} max_delta={ref.abs_difference.max():.8g}")
    np.testing.assert_allclose(y, ref.y_pred, atol=1e-5, rtol=0)


def generate(predict, n, out):
    from src import generator as g, features as f
    np.random.seed(42)
    random.seed(42)
    torch.manual_seed(42)
    train = g.load_data(DATA)
    x = train.loc[train.year < 2025, g.ELEMENTS].to_numpy(float)
    wae = g.load_wae(WEIGHTS / "WAE_model_weights_pw.pth")
    samples = g.generate_wae_mcmc(wae, x / (x.sum(1, keepdims=True) + 1e-10), n)
    assert len(samples) == n and np.isfinite(samples).all() and samples.min() >= 0
    np.testing.assert_allclose(samples.sum(1), 1, atol=1e-5)
    candidates = pd.DataFrame(samples, columns=g.ELEMENTS)
    wt = np.array([g.atomic_to_wt(c) for c in samples]) * 100
    candidates[[e + "_wt%" for e in g.ELEMENTS]] = wt
    table = f.build_full_candidates(candidates, f.load_train_data(DATA))
    table.drop(columns=f.TARGET_COL, inplace=True)
    raw = predict(table)
    assert np.isfinite(raw).all()
    table.insert(0, "raw_mm_yr", raw)
    table.insert(1, "clipped_mm_yr", np.maximum(raw, 0))
    table.insert(2, "negative_raw", raw < 0)
    table.sort_values("clipped_mm_yr", kind="stable").to_excel(out / "candidates.xlsx", index=False)
    print(f"{len(raw)} candidates, {(raw < 0).sum()} negative raw predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    data = model.load_and_preprocess(DATA)
    predict = predictor(data)
    verify(data, predict, args.out)
    if not args.verify_only:
        generate(predict, args.n, args.out)
    print("Output:", args.out)
