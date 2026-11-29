"""Retrain the production R20 and pool-A gain/dd regressors on this machine.

Same loader, features and hyper-parameters as train_v16_full.py / train_lgbm_maxgain.py.
Missing main tables come from output/rebuilt_main/ (scripts/rebuild_main_features.py).
Writes only under output/r20_latest/. Nothing in output/production or output/lgbm_maxgain.

  --stage A    control: R20 trained to 2026-04-13 (same end as the production model)
  --stage BC   B: R20 to 2026-09-22, original procedure; C: refit on all rows with B's tree count
  --stage D    all rows to 2026-09-22 with the production tree count
  --stage GD   regressor_gain / regressor_dd to 2026-09-22, same two variants
"""
from __future__ import annotations
import argparse, gc, json, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train_v15_refresh as L
import train_v16_full as T

OUT = ROOT / "output/r20_latest"
REBUILT = ROOT / "output/rebuilt_main"
LATEST = "20260922"

_orig_concat = L._load_concat


def _concat(main_path: Path, ext_globs: list, columns=None):
    if not main_path.exists():
        alt = REBUILT / main_path.parent.name / main_path.name
        if alt.exists():
            print(f"    main table from rebuilt: {alt.relative_to(ROOT)}", flush=True)
            main_path = alt
        elif main_path.name != "max_gain_labels.parquet":
            raise FileNotFoundError(f"missing main table: {main_path}")
    return _orig_concat(main_path, ext_globs, columns)


L._load_concat = _concat


def old_features():
    m = json.loads((ROOT / "output/production/r20_v16_all_nost/feature_meta.json").read_text(encoding="utf-8"))
    return m["feature_cols"]


AMOUNT_SCALED = ("amount_1d", "amount_5d_avg", "amount_20d_avg")


def load(end, amount_unit):
    """amount_unit 'lots' = what the daily update writes (Tushare); 'shares' = what the old model was trained on.
    All local amount files (rebuilt main and ext) are in lots."""
    df = L.load_window("20240102", end, with_mfk=True)
    if amount_unit == "shares":
        for c in AMOUNT_SCALED:
            df[c] = df[c] * 100.0
        df["amount_log"] = np.log1p(np.expm1(df["amount_log"].astype("float64")) * 100.0)
    print(f"amount unit: {amount_unit}; amount_1d median {df['amount_1d'].median():.3f}", flush=True)
    names = df["industry"].fillna("unknown").astype(str)
    industries = pd.Categorical(names, categories=sorted(names.unique()))
    feat = [c for c in df.columns if c not in L.EXCLUDE and pd.api.types.is_numeric_dtype(df[c])]
    want, got = set(old_features()) - {"industry_id"}, set(feat)
    print(f"rows {len(df):,}; features {len(feat)}; missing vs old model {sorted(want - got)}; extra {sorted(got - want)}", flush=True)
    if want != got:
        raise SystemExit("feature set differs from the production model; stop")
    feat = [c for c in old_features() if c != "industry_id"]     # same column order as production
    for c in feat:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    return df, feat, industries


def refit_all(name, source, df, feat, industries, y, trees=None):
    """Refit on every labelled row with the tree count chosen by early stopping in `source`."""
    meta = json.loads((OUT / source / "meta.json").read_text(encoding="utf-8"))
    if trees:
        meta["best_iter"], source_note = trees, "production model r20_v16_all_nost (fixed before fitting)"
    else:
        source_note = source
    d = df[feat + ["industry", y]].dropna(subset=[y])
    n_all = len(d)
    take = int(1_800_000 / 0.9)                                  # keep the same share of rows per tree as B
    if n_all > take:
        d = d.sample(n=take, random_state=42)
    X = d[feat].astype("float32").copy()
    X["industry_id"] = pd.Categorical(d["industry"].fillna("unknown"), categories=industries.categories).codes
    booster = lgb.train(
        dict(objective="regression", learning_rate=0.04, num_leaves=63, min_data_in_leaf=300,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5, lambda_l1=0.1, lambda_l2=0.1,
             max_bin=127, force_col_wise=True, seed=42, num_threads=4, verbosity=-1),
        lgb.Dataset(X, label=d[y].astype("float32"), categorical_feature=["industry_id"]),
        num_boost_round=meta["best_iter"])
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out / "classifier.txt"))
    shutil.copy(OUT / source / "feature_meta.json", out / "feature_meta.json")
    p = booster.predict(X.sample(n=300_000, random_state=1))
    (out / "meta.json").write_text(json.dumps({
        "best_iter": meta["best_iter"], "iter_from": source_note, "amount_unit": "lots", "n_labelled_rows": n_all, "n_fit": len(X),
        "n_features": X.shape[1], "train_window": f"20240102-{LATEST}", "split": "all rows, no validation",
        "anchor_p5": float(np.quantile(p, .05)), "anchor_p50": float(np.quantile(p, .5)),
        "anchor_p95": float(np.quantile(p, .95)), "anchor_note": "in-sample predictions"}, indent=2), encoding="utf-8")
    print(f"  [{name}] refit rows {len(X):,} of {n_all:,}, trees {meta['best_iter']}", flush=True)


def stage_r20(end, name, amount_unit):
    df, feat, industries = load(end, amount_unit)
    T.OUT_BASE, T.TRAIN_START, T.TRAIN_END = OUT, "20240102", end
    OUT.mkdir(parents=True, exist_ok=True)
    T.train_regressor_full(name, df, feat, industries, "r20")
    mp = OUT / name / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["amount_unit"] = amount_unit
    mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return df, feat, industries


def stage_d():
    """D: all rows to 2026-09-22, tree counts copied from the production models (no early stopping)."""
    df, feat, industries = load(LATEST, "lots")
    trees = json.loads((ROOT / "output/production/r20_v16_all_nost/meta.json").read_text(encoding="utf-8"))["best_iter"]
    refit_all("r20_D_fixedtrees_to0922", "r20_B_to0922", df, feat, industries, "r20", trees=trees)


def stage_gd():
    import train_lgbm_maxgain as G
    labels = pd.concat([pd.read_parquet(p, columns=["ts_code", "trade_date", "max_gain_20", "max_dd_20"])
                        for p in sorted((ROOT / "output/labels").glob("max_gain_labels*.parquet"))])
    labels["trade_date"] = labels.trade_date.astype(str)
    labels = labels.drop_duplicates(["ts_code", "trade_date"], keep="last")
    old = json.loads((ROOT / "output/lgbm_maxgain/feature_meta.json").read_text(encoding="utf-8"))["feature_cols"]
    parts = []
    for sub in ("factor_groups", "factor_groups_extension"):
        for p in sorted((ROOT / "output/factor_lab_3y" / sub).glob("*.parquet")):
            d = pd.read_parquet(p)
            d["trade_date"] = d.trade_date.astype(str)
            parts.append(d[(d.trade_date >= "20240401") & (d.trade_date <= LATEST)])
    full = pd.concat(parts, ignore_index=True).drop_duplicates(["ts_code", "trade_date"], keep="last")
    full = full.merge(labels, on=["ts_code", "trade_date"], how="inner").dropna(subset=["max_gain_20", "max_dd_20"])
    miss = [c for c in old if c != "industry_id" and c not in full.columns]
    if miss:
        raise SystemExit(f"gain/dd features missing: {miss}")
    names = full.industry.fillna("unknown").astype(str)
    cats = sorted(names.unique())
    full["industry_id"] = pd.Categorical(names, categories=cats).codes
    days = sorted(full.trade_date.unique())
    cut = days[int(len(days) * 0.9)]
    tr, va = full[full.trade_date < cut], full[full.trade_date >= cut]
    print(f"gain/dd: train {len(tr):,} (<{cut}) val {len(va):,} (..{days[-1]})", flush=True)
    for variant in ("B", "C"):
        (OUT / f"maxgain_{variant}").mkdir(parents=True, exist_ok=True)
        (OUT / f"maxgain_{variant}/feature_meta.json").write_text(json.dumps(
            {"feature_cols": old, "industry_map": {s: i for i, s in enumerate(cats)},
             "train_period": ["20240401", LATEST]}, ensure_ascii=False, indent=2), encoding="utf-8")
    prod = json.loads((ROOT / "output/lgbm_maxgain/meta.json").read_text(encoding="utf-8"))
    (OUT / "maxgain_D").mkdir(parents=True, exist_ok=True)
    shutil.copy(OUT / "maxgain_B/feature_meta.json", OUT / "maxgain_D/feature_meta.json")
    info = {}
    for key, y in (("gain", "max_gain_20"), ("dd", "max_dd_20")):
        m, _, ic, rmse = G.train_one(y, tr[old], tr[y], va[old], va[y], ["industry_id"])
        m.booster_.save_model(str(OUT / f"maxgain_B/regressor_{key}.txt"))
        trees = int(m.best_iteration_)
        c = lgb.train(dict(objective="regression", learning_rate=0.05, num_leaves=127, min_data_in_leaf=300,
                           feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5, lambda_l1=0.1,
                           lambda_l2=0.1, seed=42, verbosity=-1),
                      lgb.Dataset(full[old], label=full[y], categorical_feature=["industry_id"]),
                      num_boost_round=trees)
        c.save_model(str(OUT / f"maxgain_C/regressor_{key}.txt"))
        dm = lgb.train(dict(objective="regression", learning_rate=0.05, num_leaves=127, min_data_in_leaf=300,
                            feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5, lambda_l1=0.1,
                            lambda_l2=0.1, seed=42, verbosity=-1),
                       lgb.Dataset(full[old], label=full[y], categorical_feature=["industry_id"]),
                       num_boost_round=prod[f"best_iter_{key}"])
        dm.save_model(str(OUT / f"maxgain_D/regressor_{key}.txt"))
        info[key] = {"trees": trees, "val_rank_ic_B": float(ic), "val_rmse_B": float(rmse), "val_start": cut}
    (OUT / "maxgain_B/meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "BC", "D", "GD"], required=True)
    a = ap.parse_args()
    t0 = time.time()
    if a.stage == "A":
        stage_r20("20260413", "r20_A_control_to0413", "shares")
    elif a.stage == "BC":
        df, feat, industries = stage_r20(LATEST, "r20_B_to0922", "lots")
        gc.collect()
        refit_all("r20_C_refit_to0922", "r20_B_to0922", df, feat, industries, "r20")
    elif a.stage == "D":
        stage_d()
    else:
        stage_gd()
    print(f"done {time.time() - t0:.0f}s", flush=True)
