"""One acquisition step on the generated demo pool using the archived baseline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
import demo
from src import year_split_replay as m


def main():
    df = m.load_and_preprocess(demo.DATA)
    pool = pd.read_excel("results/candidates.xlsx")
    net, transform, scale = demo.predictor(df, components=True)
    x, z = transform(pool)
    torch.manual_seed(42)
    net.train()
    with torch.no_grad():
        samples = np.stack([scale.inverse_transform(net(x,z).numpy()).ravel() for _ in range(30)])
    mean, std = samples.mean(0), samples.std(0)
    best = df.loc[df.year < 2025, m.TARGET_COL].min()
    u = (best - mean)/(std + 1e-9)
    ei = (best - mean)*norm.cdf(u) + std*norm.pdf(u)
    ei[std < 1e-10] = 0
    pool["mean_raw"] = mean
    pool["sigma"] = std
    pool["lower_bound"] = mean - std
    pool["expected_improvement"] = ei
    for col in ["mean_raw", "lower_bound", "expected_improvement"]:
        pool["rank_"+col] = pool[col].rank(ascending=col!="expected_improvement",method="min")
    pool.to_excel("results/acquisition.xlsx",index=False)
    print("Scored",len(pool),"candidates using 30 MC passes.")


if __name__ == "__main__":
    main()
