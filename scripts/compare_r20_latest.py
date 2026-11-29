"""Compare predictions of the production R20 and the retrained variants. No outcome labels are used.

Days 2026-08-06..2026-09-22, same stocks and features for every model. 'old/shares' is the production model
fed the unit it was trained on; 'old/lots' is the same model fed what the daily update writes.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_r20_latest as R

df, feat, _ = R.load("20260922", "lots")
df = df[df.trade_date >= "20260806"].reset_index(drop=True)
shares = df.copy()
for c in R.AMOUNT_SCALED:
    shares[c] = shares[c] * 100.0
shares["amount_log"] = np.log1p(np.expm1(shares["amount_log"].astype("float64")) * 100.0)


def predict(folder, x):
    meta = json.loads((folder / "feature_meta.json").read_text(encoding="utf-8"))
    X = x.reindex(columns=meta["feature_cols"]).copy()
    X["industry_id"] = x.industry.fillna("unknown").astype(str).map(meta["industry_map"]).fillna(-1).astype(int)
    return lgb.Booster(model_file=str(folder / "classifier.txt")).predict(X.astype("float32"))


old = R.ROOT / "output/production/r20_v16_all_nost"
preds = {"old/shares": predict(old, shares), "old/lots": predict(old, df),
         "A_control/shares": predict(R.OUT / "r20_A_control_to0413", shares)}
for k, d in (("B/lots", "r20_B_to0922"), ("C/lots", "r20_C_refit_to0922"), ("D/lots", "r20_D_fixedtrees_to0922")):
    preds[k] = predict(R.OUT / d, df)
P = df[["ts_code", "trade_date"]].assign(**preds)


def agree(a, b):
    corr, overlap = [], []
    for _, g in P.groupby("trade_date"):
        corr.append(g[a].rank().corr(g[b].rank()))
        overlap.append(len(set(g.nlargest(100, a).ts_code) & set(g.nlargest(100, b).ts_code)))
    return np.mean(corr), np.mean(overlap)


print(f"days {P.trade_date.nunique()}, rows {len(P):,}")
print("pair                              rank_corr  top100_overlap")
for a, b in [("old/shares", "old/lots"), ("old/shares", "A_control/shares"), ("old/shares", "B/lots"),
             ("old/shares", "C/lots"), ("old/shares", "D/lots"), ("old/lots", "D/lots")]:
    c, o = agree(a, b)
    print(f"{a:16s} vs {b:16s} {c:9.4f}  {o:6.1f}/100")
print("\nprediction spread (5% / 50% / 95%), distinct values per day")
for k in preds:
    q = np.quantile(P[k], [.05, .5, .95])
    print(f"  {k:18s} {q[0]:7.2f} {q[1]:6.2f} {q[2]:6.2f}   {P.groupby('trade_date')[k].nunique().mean():.0f}")
