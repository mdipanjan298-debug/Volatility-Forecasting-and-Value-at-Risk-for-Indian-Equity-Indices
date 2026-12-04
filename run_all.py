"""Run the whole pipeline:  python run_all.py

Options
  --refresh          re-download data (otherwise frozen CSVs in data/raw are reused)
  --recompute        redo the rolling forecasts even if results/forecasts_*.csv exist
  --fast             re-estimate every 63 days instead of 21 (quicker, slightly less precise)
  --jobs N           run the six GARCH-family models in parallel on N cores
  --allow-synthetic  only for testing the code when real data cannot be downloaded
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import config as C
from volvar import data as D
from volvar import stats_tests as T
from volvar import analysis as A
from volvar import forecast as F
from volvar import evaluate as E
from volvar import risk as R
from volvar import stress as S
from volvar import plots as P
from volvar import report as REP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--window", type=int, default=C.WINDOW)
    ap.add_argument("--refit-every", type=int, default=None)
    a = ap.parse_args()
    refit = a.refit_every or (63 if a.fast else C.REFIT_EVERY)
    np.random.seed(C.SEED)
    C.RESULTS.mkdir(exist_ok=True)
    C.FIGS.mkdir(exist_ok=True)
    t0 = time.time()

    print("[1/7] data")
    data, source = D.build_dataset(a.refresh, a.allow_synthetic)
    vix = data.get(C.VIX_NAME)
    vix_close = vix["close"] if vix is not None else None
    synthetic = source.startswith("SYNTHETIC")
    meta = {"source": source, "window": a.window, "refit_every": refit, "synthetic": synthetic}
    tables, figs = {}, {}

    for name in C.INDICES:
        tag = name.replace(" ", "_")
        prep = data[name]
        r = prep["r"]
        print(f"\n=== {name}: {len(r)} returns, {r.index[0].date()} -> {r.index[-1].date()}")
        tb = {}
        figs[name] = {}

        print("[2/7] exploratory analysis and tests")
        desc, tests, dep, asym = T.eda_tables(r.values, prep["close"].values)
        tb["descriptive"] = desc.to_frame("value")
        tb["stationarity"], tb["dependence"], tb["asymmetry"] = tests, dep, asym.to_frame("value")
        figs[name]["eda"] = P.eda_figures(name, prep, vix_close)

        print("[3/7] in-sample estimation (full sample)")
        comp, params = A.insample_tables(r.values)
        tb["insample_comparison"], tb["insample_params"] = comp, params

        print("[4/7] rolling out-of-sample forecasts (slowest step)")
        fpath = C.RESULTS / f"forecasts_{tag}.csv"
        if fpath.exists() and not a.recompute:
            print("    using cached", fpath.name)
            fc = F.load_forecasts(fpath)
        else:
            fc = F.run_all_forecasts(r, a.window, refit, jobs=a.jobs)
            F.save_forecasts(fc, fpath)
        idx = fc["EWMA"].index
        meta[name] = {"oos_start": str(idx[0].date()), "oos_end": str(idx[-1].date()),
                      "oos_days": int(len(idx))}

        print("[5/7] forecast evaluation")
        prox = E.proxies(prep, idx)
        losses = E.loss_frames(fc, prox)
        summ = E.summary_table(losses)
        tb["forecast_summary"] = summ
        tb["dm_vs_GARCH-N"] = E.dm_vs(losses, "QLIKE_r2", "GARCH-N")
        tb["dm_vs_EWMA"] = E.dm_vs(losses, "QLIKE_r2", "EWMA")
        tb["dm_vs_Constant"] = E.dm_vs(losses, "QLIKE_r2", "Constant")
        tb["dm_vs_GARCH-N_MSE"] = E.dm_vs(losses, "MSE_r2", "GARCH-N")
        dm_stat, dm_p = E.dm_matrix(losses, "QLIKE_r2")
        tb["dm_matrix_stat"], tb["dm_matrix_p"] = dm_stat, dm_p
        tb["qlike_by_year"] = E.by_year(losses, "QLIKE_r2")
        figs[name]["forecast"] = P.forecast_figures(name, fc, prox, summ)
        figs[name]["forecast"].append(P.dm_heatmap(name, dm_p, dm_stat))

        print("[6/7] VaR / Expected Shortfall, backtests, stress")
        var_df = R.build_var(r, fc)
        bt = R.backtest_table(var_df)
        tb["backtest"] = bt
        var_df.to_csv(C.RESULTS / f"var_{tag}.csv", index=False)
        tb["loss_by_period"] = S.loss_by_period(losses)
        tb["viol99_by_period"] = S.violations_by_period(var_df, "99%")
        tb["viol95_by_period"] = S.violations_by_period(var_df, "95%")
        tb["reaction_days"] = S.reaction_table(fc)
        if vix_close is not None and name == "Nifty 50":
            tb["vix_comparison"] = A.vix_comparison(fc, vix_close)
        elif vix_close is not None:
            tb["vix_comparison"] = A.vix_comparison(fc, vix_close)
        figs[name]["risk"] = [x for x in (P.var_figure(name, var_df), P.backtest_figure(name, bt),
                                          P.vix_figure(name, fc, vix_close)) if x]
        figs[name]["stress"] = P.stress_figure(name, fc, var_df, prox)

        for k, v in tb.items():
            v.to_csv(C.RESULTS / f"{tag}__{k}.csv")
        tables[name] = tb

    (C.RESULTS / "run_meta.json").write_text(json.dumps(meta, indent=2))
    (C.RESULTS / "figures_index.json").write_text(json.dumps(figs, indent=2))

    print("\n[7/7] report")
    REP.build_report(tables, figs, meta, data)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Open results/report.md (and report.pdf), "
          f"or run:  streamlit run app.py")


if __name__ == "__main__":
    main()
