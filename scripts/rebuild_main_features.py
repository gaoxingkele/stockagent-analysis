"""Rebuild the missing main feature tables from the local daily / moneyflow caches.

--check : recompute dates for which production-made day files exist (rebuild_manifest
          'kept_production') and compare column by column; also compare value ranges with
          the ranges stored in the R20 model file.
--build : write output/rebuilt_main/<dir>/<stem>.parquet (aux 2024-01-02..2026-01-26;
          cogalpha features and 10-day labels 2024-01-02..2026-09-22).
Raw caches start 2024-01-02, so rolling features have partial warm-up in early 2024.
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import rebuild_v12_features as R
import extract_cogalpha_features as CG

OUT = ROOT / "output/rebuilt_main"
END_ALL = "20261029"


def compute_aux(daily, start, end, keys=None):
    for mod in (R._am, R._mfk, R._pyr, R._v7):
        mod.START, mod.END = start, end
    parts = {k: [] for k in R.AUX}
    errors = {k: 0 for k in R.AUX}
    for i, (ts, d) in enumerate(sorted(daily.items()), 1):
        if len(d) < 60:
            continue
        ohlc = list(zip(d.trade_date, d.open, d.high, d.low, d.close, d.vol))
        jobs = [("amount", lambda: R._am.compute_amount_features(ohlc, start, end).assign(ts_code=ts))]
        mp = R.MF_CACHE / f"{ts}.parquet"
        if mp.exists():
            mf = pd.read_parquet(mp)
            mf["trade_date"] = mf.trade_date.astype(str)
            close = list(zip(d.trade_date, d.close))
            jobs += [("mf1", lambda: R.compute_mf_v1(mf)), ("mfk", lambda: R._mfk.compute_mfk(mf, close)),
                     ("pyr", lambda: R._pyr.compute_pyramid_v2(mf)), ("v7", lambda: R._v7.compute_v7(mf, close))]
        for key, fn in jobs:
            try:
                x = fn()
                if x.empty:
                    continue
                x = x[(x.trade_date.astype(str) >= start) & (x.trade_date.astype(str) <= end)]
                if not x.empty:
                    parts[key].append(x)
            except Exception:  # noqa: BLE001  same tolerance as production; counted below
                errors[key] += 1
        if i % 1000 == 0:
            print(f"  aux [{i}/{len(daily)}]", flush=True)
    print("  per-stock errors:", errors, flush=True)
    return {k: pd.concat(v, ignore_index=True) for k, v in parts.items() if v}


def compute_cog(daily, start, end):
    CG.START, CG.END = start, end
    feats, labels = [], []
    for ts, d in sorted(daily.items()):
        # production read TDX .day volume (shares); the Tushare cache is in lots of 100 shares
        ohlc = list(zip(d.trade_date, d.open, d.high, d.low, d.close, d.vol * 100.0))
        f, l = CG.compute_features_and_labels(ohlc, start, end)
        for r in f: r["ts_code"] = ts
        for r in l: r["ts_code"] = ts
        feats += f; labels += l
    return pd.DataFrame(feats), pd.DataFrame(labels)


def model_ranges():
    txt = (ROOT / "output/production/r20_v16_all_nost/classifier.txt").read_text()
    names = re.search(r"^feature_names=(.*)$", txt, re.M).group(1).split()
    infos = re.search(r"^feature_infos=(.*)$", txt, re.M).group(1).split()
    out = {}
    for n, s in zip(names, infos):
        m = re.match(r"\[(.+):(.+)\]$", s)
        if m:
            out[n] = (float(m.group(1)), float(m.group(2)))
    return out


def check(daily):
    man = json.loads((ROOT / "output/r20_history/rebuild_manifest.json").read_text(encoding="utf-8"))
    kept = [Path(s.replace("\\", "/")) for r in man["runs"] for s in r["kept_production"]]
    days = sorted({"2026" + p.stem[-4:] for p in kept})
    got = compute_aux(daily, days[0], days[-1])
    print(f"production days: {len(days)} ({days[0]}..{days[-1]})")
    for key, (out_dir, name) in R.AUX.items():
        files = [ROOT / p for p in kept if p.name.startswith(name + "_ext_") and p.parent.name == out_dir.name]
        prod = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        prod["trade_date"] = prod.trade_date.astype(str)
        new = got[key].assign(trade_date=lambda x: x.trade_date.astype(str))
        m = prod.merge(new, on=["ts_code", "trade_date"], suffixes=("_p", "_n"))
        print(f"[{key}] prod rows {len(prod):,} matched {len(m):,}")
        for c in [c for c in prod.columns if c not in ("ts_code", "trade_date") and c in new.columns]:
            a = pd.to_numeric(m[c + "_p"], errors="coerce").astype(float)
            b = pd.to_numeric(m[c + "_n"], errors="coerce").astype(float)
            ok = a.notna() & b.notna()
            same = np.isclose(a[ok], b[ok], rtol=1e-3, atol=1e-3).mean()
            corr = np.corrcoef(a[ok], b[ok])[0, 1]
            print(f"    {c:28s} same {same:7.2%}  corr {corr:.4f}  nan_p {a.isna().mean():.2%} nan_n {b.isna().mean():.2%}")


def build(daily, cog_only=False):
    aux = {} if cog_only else compute_aux(daily, "20240102", "20260126")
    for key, (out_dir, name) in R.AUX.items():
        if key not in aux:
            continue
        p = OUT / out_dir.name / f"{name}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        aux[key].assign(trade_date=lambda x: x.trade_date.astype(str)).to_parquet(p, index=False)
        print(p.relative_to(ROOT), f"{len(aux[key]):,}")
    feat, lab = compute_cog(daily, "20240102", "20260922")
    d = OUT / "cogalpha_features"; d.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(d / "features.parquet", index=False)
    lab.to_parquet(d / "labels_10d.parquet", index=False)
    print(f"cogalpha features {len(feat):,} labels {len(lab):,} last {feat.trade_date.max()}")
    rng = model_ranges()
    print("\ncogalpha: rebuilt min/max vs range stored in the old R20 model")
    for c in feat.columns:
        if c in rng:
            w = feat.loc[feat.trade_date <= "20260413", c]
            print(f"    {c:28s} <=0413 [{w.min():.6g}, {w.max():.6g}]")
            print(f"    {c:28s} rebuilt [{feat[c].min():.6g}, {feat[c].max():.6g}]  model [{rng[c][0]:.6g}, {rng[c][1]:.6g}]"
                  f"  q99 {feat[c].quantile(.99):.6g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--build-cog", action="store_true")
    a = ap.parse_args()
    daily = R.load_daily(END_ALL)
    print(f"daily: {len(daily)} stocks", flush=True)
    if a.check:
        check(daily)
    if a.build:
        build(daily)
    if a.build_cog:
        build(daily, cog_only=True)
