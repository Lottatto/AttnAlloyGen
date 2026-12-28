"""Compare actual outputs with the separately supplied paper Source Data workbook."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

w = pd.ExcelFile(sys.argv[1])
a = w.parse("Figure 3a", header=None)
for stem, start in [("shap_values_per_sample",3),("shap_feature_values_scaled",105)]:
    source = a.iloc[start:start+100,3:16].to_numpy(float)
    run = pd.read_csv("results/shap/"+stem+".csv").to_numpy(float)
    print(stem,run.shape,"max delta",abs(source-run).max())
    np.testing.assert_allclose(run,source,atol=5.1e-6,rtol=5.1e-6)
att = pd.read_csv("results/seed_8192/attention_maps/attn_values_seed8192.csv")
grid = att.pivot(index="text_feature",columns="element",values="attn_mean")
ref = w.parse("Figure 3e",skiprows=2).iloc[:,2:].set_index("Process feature")
delta = abs(grid.loc[ref.index,ref.columns].values-ref.values)
print("Attention",delta.shape,"max delta",delta.max())
np.testing.assert_allclose(delta,0,atol=5.1e-7)
for filename, output in [("checkpoint_scores.csv", "checkpoint_comparison.csv"),
                         ("rounds.csv", "round_comparison.csv")]:
    rounds = Path("results") / filename
    if not rounds.exists():
        print("Skipping missing", rounds)
        continue
    print("Checking", rounds)
    base = w.parse("Supplementary Figure 23",skiprows=2)
    scores = {k:r2_score(g.iloc[:,6],g.iloc[:,7]) for k,g in base.groupby("Model")}
    df = pd.read_csv(rounds)
    df["source_r2"] = df.name.map(scores)
    df["delta"] = df.r2 - df.source_r2
    print(df.to_string(index=False))
    df.to_csv(rounds.with_name(output), index=False)
    if filename == "checkpoint_scores.csv":
        if len(df) != len(scores) or set(df.name) != set(scores):
            raise ValueError("Checkpoint labels differ from Supplementary Figure 23")
        np.testing.assert_allclose(df.delta, 0, atol=1e-5, rtol=0)
