"""
Template script for orchestrating Active Learning experiments.

This script:
  • loads a base config (e.g., config_example.json)
  • iterates datasets × n_estimators × max_depth × repeats
  • calls run_active_learning_comparison (wrapper around your framework)
  • writes one JSON record per run (per-method results + derived stats)
  • aggregates across runs to produce mean ± 95% CI summaries
"""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.polynomial import roots

import utils
from active_learning_framework import (
    ActiveLearningFrameworkRegression,
    ActiveLearningFrameworkClassification,
)
from data_loader import DatasetLoaderRegression, DatasetLoaderClassification

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def _pick_metric(res: dict):
        if "rmse_scores" in res: return "rmse", res['rmse_scores'], res['rmse_scores_test']
        if "log_losses" in res: return "logloss", res['log_losses'], res['log_losses_test']
        raise ValueError("No usable metric curve in result")



# --- AULC (fraction domain) ---------------------------------------------------

def _segmented_aulc_from_curve(
    n_labeled: np.array,
    total_train_size: int,
    curve: List[float],
    segments: Tuple[float, float, float, float] = (0.0, 0.25, 0.75, 1.0),
    normalize: bool = True,
) -> Dict[str, float]:
    """Normalized area (avg loss) over segments [s0,s1], [s1,s2], [s2,s3]."""
    x = np.asarray(n_labeled, dtype=float)
    if total_train_size <= 0:
        total_train_size = int(x.max()) if x.size else 1
    x = x / float(total_train_size)
    y = np.asarray(curve, dtype=float)
    if x.size == 0 or y.size == 0:
        return {"seg_aulc_0_25": np.nan, "seg_aulc_25_75": np.nan, "seg_aulc_75_100": np.nan}
    order = np.argsort(x)
    x = np.clip(x[order], 0.0, 1.0)
    y = y[order]

    def _partial(a: float, b: float) -> float:
        a0 = max(a, float(x.min()))
        b0 = min(b, float(x.max()))
        if not (a0 < b0):
            return float("nan")
        xa = float(np.interp(a0, x, y))
        xb = float(np.interp(b0, x, y))
        mask = (x > a0) & (x < b0)
        xs = np.concatenate([[a0], x[mask], [b0]])
        ys = np.concatenate([[xa], y[mask], [xb]])
        area = float(np.trapz(ys, xs))
        return area / (b0 - a0) if normalize else area

    s0, s1, s2, s3 = segments
    return {
        "seg_aulc_0_25": _partial(s0, s1),
        "seg_aulc_25_75": _partial(s1, s2),
        "seg_aulc_75_100": _partial(s2, s3),
    }


def _full_aulc_fraction_domain(n_labeled: List[int], total_train_size: int, curve: List[float], normalize: bool = True) -> float:
    """AULC on fraction domain [0,1]. Returns avg loss if normalize=True."""
    x = np.asarray(n_labeled, dtype=float)
    if total_train_size <= 0:
        total_train_size = int(x.max()) if x.size else 1
    x = x / float(total_train_size)
    y = np.asarray(curve, dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    order = np.argsort(x)
    x = np.clip(x[order], 0.0, 1.0)
    y = y[order]
    area = float(np.trapz(y, x))
    return area / (x.max() - x.min()) if (normalize and x.max() > x.min()) else area


# --- Per-run enrichment -------------------------------------------------------

def _add_segmented_aulc_and_best_by_val(
    method_result: Dict[str, Any],
    total_train_size: int,
) -> Dict[str, Any]:
    selection_metric, loss_val, loss_test = _pick_metric(method_result)
    res = method_result
    n_labeled = res.get("n_labeled")

    if n_labeled and loss_test:
        segs = _segmented_aulc_from_curve(n_labeled, total_train_size, loss_test)
        res.update(segs)
        res["full_aulc_0_100"] = _full_aulc_fraction_domain(n_labeled, total_train_size, loss_test)
    else:
        res.update({"seg_aulc_0_25": None, "seg_aulc_25_75": None, "seg_aulc_75_100": None, "full_aulc_0_100": None})

    if loss_val and loss_test:
        t_star = int(np.argmin(loss_val))
        res["best_iter_by_val"] = t_star
        res["best_by_val_loss"] = float(loss_val[t_star])
        res["best_by_val_test_loss"] = float(loss_test[t_star])
    else:
        res["best_iter_by_val"] = None
        res["best_by_val_loss"] = None
        res["best_by_val_test_loss"] = None
    return res


# -----------------------------------------------------------------------------
# Core runner for one dataset/seed/hparam combo
# -----------------------------------------------------------------------------

def run_active_learning_comparison(
    config: Dict[str, Any],
    n_estimators: int,
    max_depth: int,
    seed: int,
    methods: Iterable[str],
    results_dir: str,
    run_id: str,
) -> Dict[str, Any]:
    """
    Execute active learning comparison for a single dataset/seed/hyperparam
    configuration. Returns a record with metadata and per-method results enriched
    with budgeted endpoints and best-by-validation.
    """
    cfg = config.copy()
    cfg["n_estimators"] = n_estimators
    cfg["max_depth"] = max_depth
    cfg["random_state"] = seed
    task = cfg.get("task")

    loader = DatasetLoaderRegression(cfg) if task == "regression" else DatasetLoaderClassification(cfg)
    X_train, X_test, y_train, y_test, X_pool, y_pool = loader.load_benchmark_dataset()

    total_train_size = len(X_train) + len(X_pool)
    batch_fraction = cfg.get("batch_size", 0.02)
    batch_size = max(1, int(batch_fraction * total_train_size))
    n_iterations = int(cfg.get("n_iterations", 30))

    # Framework
    if task == "regression":
        framework = ActiveLearningFrameworkRegression(
            initial_X=X_train,
            initial_y=y_train,
            pool_X=X_pool,
            pool_y=y_pool,
            test_X=X_test,
            test_y=y_test,
            config=cfg,
        )
    else:
        framework = ActiveLearningFrameworkClassification(
            initial_X=X_train,
            initial_y=y_train,
            pool_X=X_pool,
            pool_y=y_pool,
            test_X=X_test,
            test_y=y_test,
            config=cfg,
        )

    # Run per method
    results: Dict[str, Any] = {}
    for method in methods:
        try:
            res = framework.evaluate_method(method=method, n_iterations=n_iterations, batch_size=batch_size)
            res = _add_segmented_aulc_and_best_by_val(res, total_train_size)
        except Exception as exc:
            res = None
            print(f"Method {method} failed on run {run_id} with error: {exc}")
        results[method] = res

    record: Dict[str, Any] = {
        "dataset": cfg.get("dataset"),
        "random_state": seed,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "n_iterations": n_iterations,
        "batch_fraction": batch_fraction,
        "methods": list(methods),
        "results": results,
        "total_train_size": total_train_size,
        "selection_metric": "val_rmse",
    }

    Path(results_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(results_dir) / f"{run_id}.json"
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)

    return record


# -----------------------------------------------------------------------------
# Aggregation across runs (mean ± 95% CI)
# -----------------------------------------------------------------------------

def aggregate_runs(records: List[Dict[str, Any]], alpha: float = 0.95) -> Dict[str, Any]:
    import scipy.stats as st

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        for method, res in (rec.get("results") or {}).items():
            if res is None:
                continue
            grouped.setdefault(method, []).append(res)

    def _mean_ci(xs: List[float]) -> Tuple[float, Tuple[float, float]]:
        # Coerce possibly nested/array values to scalars
        vals: List[float] = []
        for v in xs:
            arr = np.asarray(v)
            if arr.size == 0:
                continue
            vals.append(float(arr.mean()))
        a = np.asarray(vals, dtype=float)
        if a.size == 0:
            return float("nan"), (float("nan"), float("nan"))
        m = float(a.mean())
        if a.size == 1:
            return m, (m, m)
        se = float(st.sem(a, axis=0))
        tcrit = float(st.t.ppf((1 + alpha) / 2, df=a.size - 1))
        return m, (m - tcrit * se, m + tcrit * se)

    summary: Dict[str, Any] = {}
    for method, runs in grouped.items():
        final_aulc = [r.get("full_aulc_0_100") for r in runs if r.get("full_aulc_0_100") is not None]
        seg_0_25 = [r.get("seg_aulc_0_25") for r in runs if r.get("seg_aulc_0_25") is not None]
        seg_25_75 = [r.get("seg_aulc_25_75") for r in runs if r.get("seg_aulc_25_75") is not None]
        seg_75_100 = [r.get("seg_aulc_75_100") for r in runs if r.get("seg_aulc_75_100") is not None]
        bbv_loss = [r.get("best_by_val_test_loss") for r in runs if r.get("best_by_val_test_loss") is not None]

        s: Dict[str, Any] = {"n_runs": len(runs)}
        if final_aulc:
            m, ci = _mean_ci(final_aulc)
            s.update({"aulc_0_100_mean": m, "aulc_0_100_ci": ci})
        if seg_0_25:
            m, ci = _mean_ci(seg_0_25)
            s.update({"seg_aulc_0_25_mean": m, "seg_aulc_0_25_ci": ci})
        if seg_25_75:
            m, ci = _mean_ci(seg_25_75)
            s.update({"seg_aulc_25_75_mean": m, "seg_aulc_25_75_ci": ci})
        if seg_75_100:
            m, ci = _mean_ci(seg_75_100)
            s.update({"seg_aulc_75_100_mean": m, "seg_aulc_75_100_ci": ci})
        if bbv_loss:
            m, ci = _mean_ci(bbv_loss)
            s.update({"best_by_val_test_loss_mean": m, "best_by_val_test_loss_ci": ci})
        summary[method] = s
    return summary


# ============================================================================
# Report generation: param-wise tables + curves + paired tests per dataset
# ============================================================================

def generate_dataset_report_by_params(dataset_name: str, folder: str, your_method_keyword: str = "trajectory") -> dict:
    import os, json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from math import sqrt

    # --- helpers --------------------------------------------------------------
    HAS_TTEST = True
    HAS_WILCOX = True
    try:
        import scipy.stats as st
        def _ci95(a: np.ndarray):
            a = np.asarray(a, dtype=float)
            if a.ndim == 1:
                m = a.mean();
                if a.size <= 1: return m, m, m
                se = st.sem(a, axis=0); tcrit = st.t.ppf(0.975, df=a.size - 1)
                h = tcrit * se; return m, m - h, m + h
            elif a.ndim == 2:
                m = a.mean(axis=0)
                if a.shape[0] <= 1: return m, m, m
                se = st.sem(a, axis=0); tcrit = st.t.ppf(0.975, df=a.shape[0] - 1)
                h = tcrit * se; return m, m - h, m + h
            else:
                a = a.ravel(); return _ci95(a)
        from scipy.stats import ttest_rel, wilcoxon
    except Exception:
        def _ci95(a: np.ndarray):
            a = np.asarray(a, dtype=float)
            if a.ndim == 1:
                m = a.mean();
                if a.size <= 1: return m, m, m
                se = a.std(ddof=1) / np.sqrt(a.size)
                h = 1.96 * se; return m, m - h, m + h
            elif a.ndim == 2:
                m = a.mean(axis=0)
                if a.shape[0] <= 1: return m, m, m
                se = a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])
                h = 1.96 * se; return m, m - h, m + h
            else:
                a = a.ravel(); return _ci95(a)
        ttest_rel = wilcoxon = None
        HAS_TTEST = False
        HAS_WILCOX = False

    def _get_nlab(res: dict):
        return res.get("n_labeled") or []

    def _full_norm(res: dict, curve: List[float]) -> float:
        nlab = _get_nlab(res)
        if not nlab: return np.nan
        tts = int(max(nlab)) if max(nlab) > 0 else 1
        return _full_aulc_fraction_domain(nlab, tts, curve)

    def _segments_norm(res: dict, curve: List[float]) -> Tuple[float, float, float]:
        nlab = _get_nlab(res)
        if not nlab: return np.nan, np.nan, np.nan
        nlab = np.array(nlab)
        nlab = nlab - nlab[0]
        tts = int(max(nlab)) if max(nlab) > 0 else 1
        segs = _segmented_aulc_from_curve(nlab, tts, curve)
        return segs["seg_aulc_0_25"], segs["seg_aulc_25_75"], segs["seg_aulc_75_100"]

    task = 'classification' if 'Classification' in folder else 'regression'
    with open(f'config_example_{task}.json', 'r') as f:
        cfg = json.load(f)
    cfg.update({'dataset': dataset_name})
    loader = DatasetLoaderRegression(cfg) if task == "regression" else DatasetLoaderClassification(cfg)
    X_train, X_test, y_train, y_test, X_pool, y_pool = loader.load_benchmark_dataset()
    total_train_size = len(X_train) + len(X_pool)

    # Load JSONs and group by (ne, md); keep seeds
    run_files = [f for f in os.listdir(folder) if f.endswith('.json') and f != 'summary.json' and f != '_experiment_config.json']
    grouped: dict[tuple[int,int], dict[str, list[tuple[int, dict]]]] = {}
    for fn in run_files:
        with open(os.path.join(folder, fn), 'r') as f:
            rec = json.load(f)
        if rec.get('dataset') and rec['dataset'] != dataset_name: continue
        ne = int(rec.get('n_estimators', -1)); md = int(rec.get('max_depth', -1)); seed = int(rec.get('random_state', -1))
        grp = (ne, md)
        for m, res in (rec.get('results') or {}).items():
            if res is None: continue
            grouped.setdefault(grp, {}).setdefault(m, []).append((seed, res))

    outputs = {}
    for (ne, md), by_method in sorted(grouped.items()):
        # --- aggregates (means) for tables ---
        agg_rows = []
        md_rows = []
        curves = {}
        aulc_means = {}

        # For paired tests: method -> seed -> metrics
        per_seed_metrics: dict[str, dict[int, dict]] = {}

        for method, runs in by_method.items():
            aulc_vals = []
            seg1_vals = []
            seg2_vals = []
            seg3_vals = []
            bv_vals = []
            bbv_vals = []
            selection_times = []
            curves_list, nlab_list = [], []

            # seed->metrics
            per_seed_metrics[method] = {}

            for seed, res in runs:
                metric, curve, curve_test = _pick_metric(res)
                curves_list.append(np.asarray(curve, dtype=float))
                nlab = _get_nlab(res)
                if nlab: nlab_list.append(np.asarray(nlab, dtype=float))

                full_norm = float(res.get("full_aulc_0_100", _full_norm(res, curve)))
                s1, s2, s3 = _segments_norm(res, curve)

                if not np.isnan(full_norm): aulc_vals.append(full_norm)
                if not np.isnan(s1): seg1_vals.append(float(s1))
                if not np.isnan(s2): seg2_vals.append(float(s2))
                if not np.isnan(s3): seg3_vals.append(float(s3))

                bbv = res.get("best_by_val_test_loss")
                bv = res.get("best_by_val_loss")
                if bbv is None or bv is None:
                    res = _add_segmented_aulc_and_best_by_val(res, total_train_size)
                    bbv = res.get("best_by_val_test_loss")
                    bv = res.get("best_by_val_loss")
                if bbv is not None:
                    bbv_vals.append(float(bbv))
                    bv_vals.append(float(bv))

                selection_times.append(res.get('avg_selection_time'))
                per_seed_metrics[method][int(seed)] = {
                    "full": full_norm,
                    "seg1": float(s1) if not np.isnan(s1) else np.nan,
                    "seg2": float(s2) if not np.isnan(s2) else np.nan,
                    "seg3": float(s3) if not np.isnan(s3) else np.nan,
                }

            def _m(arr): return float(np.mean(arr)) if len(arr) else np.nan
            agg_rows.append({
                "method": method,
                "AULC (0–100%)": _m(aulc_vals),
                "AULC (0–25%)": _m(seg1_vals),
                "AULC (25–75%)": _m(seg2_vals),
                "AULC (75–100%)": _m(seg3_vals),
                "Best-by-Val": _m(bv_vals),
                "Best-by-Val(Test)": _m(bbv_vals),
                "Selection Time": _m(selection_times),
            })

            def _fmt(arr):
                if not len(arr): return ""
                m, lo, hi = _ci95(np.asarray(arr, dtype=float))
                return f"{m:.4f} ({lo:.4f}–{hi:.4f})"
            md_rows.append({
                "method": method,
                "AULC (0–100%)": _fmt(aulc_vals),
                "AULC (0–25%)": _fmt(seg1_vals),
                "AULC (25–75%)": _fmt(seg2_vals),
                "AULC (75–100%)": _fmt(seg3_vals),
                "Best-by-Val(Test)": _fmt(bbv_vals),
            })

            if curves_list:
                T = min(len(c) for c in curves_list)
                Y = np.stack([c[:T] for c in curves_list], axis=0)
                if nlab_list:
                    X = np.stack([x[:T] for x in nlab_list], axis=0)
                else:
                    X = np.tile(np.arange(T, dtype=float), (Y.shape[0], 1))
                curves[method] = (X, Y)
                aulc_means[method] = _m(aulc_vals)

        # Outputs root
        Path(folder).mkdir(parents=True, exist_ok=True)
        out_csv = os.path.join(folder, f"{dataset_name}_est{ne}_depth{md}_table.csv")
        import pandas as pd
        pd.DataFrame(agg_rows).to_csv(out_csv, index=False)

        out_md = os.path.join(folder, f"{dataset_name}_est{ne}_depth{md}_summary.md")
        with open(out_md, "w") as f:
            cols = ["method", "AULC (0–100%)", "AULC (0–25%)", "AULC (25–75%)", "AULC (75–100%)", "Best-by-Val(Test)"]
            f.write(f"# {dataset_name} — n_estimators={ne}, max_depth={md}\n\n")
            f.write("| " + " | ".join(cols) + " |\n")
            f.write("|" + "---|" * len(cols) + "\n")
            for row in md_rows:
                f.write("| " + " | ".join(str(row[c]) if row[c] is not None else "" for c in cols) + " |\n")

        # Curves plot
        out_png = os.path.join(folder, f"{dataset_name}_est{ne}_depth{md}_curves.png")
        if curves:
            plt.figure(figsize=(10, 6))
            budgets = (0.25, 0.75)
            def _is_y(name: str) -> bool: return your_method_keyword.lower() in name.lower()
            yours = next((m for m in curves.keys() if _is_y(m)), None)
            non_traj = [m for m in curves.keys() if not _is_y(m) and m in aulc_means]
            top_baseline = min(non_traj, key=lambda m: aulc_means[m]) if non_traj else None
            for method, (X, Y) in curves.items():
                x_mean = X.mean(axis=0)
                y_mean = Y.mean(axis=0)
                _, y_lo, y_hi = _ci95(Y)
                plt.plot(x_mean, y_mean, label=method)
                # Uncomment to plot CI
                # plt.fill_between(x_mean, y_lo, y_hi, alpha=0.15)
            def _mean_tstar(method: str):
                if method is None or method not in by_method: return None
                runs = by_method.get(method, [])
                tstars = [res.get("best_iter_by_val") for _, res in runs if isinstance(res.get("best_iter_by_val"), int)]
                if not tstars: return None
                t = int(round(np.mean(tstars)))
                X, Y = curves[method]; T = X.shape[1]
                t = max(0, min(T-1, t))
                return float(X.mean(axis=0)[t])
            #     Uncomment to show title
            # plt.title(f"{dataset_name}: n_estimators={ne}, max_depth={md} — Test curves (mean ± 95% CI)")
            plt.xlabel("# Labeled")
            plt.ylabel("Loss (lower is better)")
            plt.grid(alpha=0.25)
            plt.legend(loc='best', fontsize=8)
            plt.tight_layout()
            plt.savefig(out_png, dpi=200)
            plt.close()

        # ----------------------- Paired tests vs. top baseline ----------------
        out_tests = os.path.join(folder, f"{dataset_name}_est{ne}_depth{md}_paired_tests.md")
        with open(out_tests, "w") as f:
            f.write(f"# Paired tests vs. top baseline — {dataset_name} (n_estimators={ne}, max_depth={md})\n\n")
            # choose baseline: best mean AULC among methods not containing your keyword
            candidates = [m for m in per_seed_metrics.keys() if your_method_keyword.lower() not in m.lower()]
            if not candidates:
                f.write("No non-trajectory baseline found.\n")
            else:
                # choose min mean full across available seeds
                def _mean_full(m):
                    arr = [v['full'] for v in per_seed_metrics[m].values() if np.isfinite(v['full'])]
                    return np.mean(arr) if arr else np.inf
                baseline = min(candidates, key=_mean_full)
                f.write(f"Top baseline: **{baseline}**\n\n")

                def _paired_block(metric_key: str, label: str):
                    f.write(f"## {label}\n\n")
                    f.write("| Method | N | Mean(Method) | Mean(Baseline) | Mean Diff | t p-value | Wilcoxon p-value |\n")
                    f.write("|---|---:|---:|---:|---:|---:|---:|\n")
                    base_map = {seed: m['full'] if metric_key=='full' else m[metric_key] for seed, m in per_seed_metrics[baseline].items() if np.isfinite(m['full'] if metric_key=='full' else m[metric_key])}
                    for method in per_seed_metrics.keys():
                        if method == baseline: continue
                        meth_map = {seed: m['full'] if metric_key=='full' else m[metric_key] for seed, m in per_seed_metrics[method].items() if np.isfinite(m['full'] if metric_key=='full' else m[metric_key])}
                        common = sorted(set(base_map.keys()) & set(meth_map.keys()))
                        if not common:
                            continue
                        a = np.asarray([meth_map[s] for s in common], dtype=float)
                        b = np.asarray([base_map[s] for s in common], dtype=float)
                        mdiff = float((a - b).mean())
                        mean_m = float(a.mean()); mean_b = float(b.mean())
                        t_p = w_p = ""
                        if HAS_TTEST:
                            try:
                                tstat, p = ttest_rel(a, b, nan_policy='omit')
                                t_p = f"{p:.3g}"
                            except Exception:
                                t_p = ""
                        if HAS_WILCOX and len(a) >= 1:
                            try:
                                # use 'pratt' to include zero diffs
                                wstat, p = wilcoxon(a, b, zero_method='pratt', correction=False, alternative='two-sided', mode='auto')
                                w_p = f"{p:.3g}"
                            except Exception:
                                w_p = ""
                        f.write(f"| {method} | {len(common)} | {mean_m:.4f} | {mean_b:.4f} | {mdiff:.4f} | {t_p} | {w_p} |\n")
                    f.write("\n")

                _paired_block('full', 'AULC (0–100%)')
                _paired_block('seg1', 'AULC (0–25%)')
                _paired_block('seg2', 'AULC (25–75%)')
                _paired_block('seg3', 'AULC (75–100%)')

        outputs[(ne, md)] = {"csv": out_csv, "md": out_md, "png": out_png, "tests_md": out_tests}

    return outputs


# -----------------------------------------------------------------------------
# CLI: expand grid from config and run
# -----------------------------------------------------------------------------

def run_experiments(config, config_override=None) -> None:
    logger.info("Starting active learning comparison")
    parser = argparse.ArgumentParser(description="Run AL experiments with segmented AULC + paired tests")
    parser.add_argument("--config", default=config, help="Path to base configuration JSON")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        base = json.load(f)
    if config_override is not None:
        base.update(config_override)

    datasets = base.get("datasets") or [base.get("dataset", "california_housing")]
    n_estimators_list = base.get("n_estimators", [100, 300, 1000])
    max_depths = base.get("max_depths", [6])
    repeats = int(base.get("repeats", 5))
    methods = base.get("methods", ["trajectory_based"])
    results_dir = base.get("results_dir", "Results/Regression/ActiveLearning")

    # Seeds for repeated holdouts
    rng = np.random.RandomState(base.get("random_state", 42))
    seeds = rng.randint(0, 2**31 - 1, size=repeats).tolist()

    all_records: List[Dict[str, Any]] = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for ds in datasets:
        experiment_dir = str(Path(results_dir) / ds)
        Path(experiment_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(experiment_dir) / "_experiment_config.json", "w") as f:
            json.dump(base, f, indent=2)

        for ne in n_estimators_list:
            for md in max_depths:
                for i, seed in enumerate(seeds):
                    logger.info(f"Evaluating {ds} with n_estimators={ne}, max_depth={md}, seed={seed} (repeat {i+1}/{repeats})...")
                    run_id = f"{ds}_est{ne}_depth{md}_run{i}"
                    cfg = deepcopy(base)
                    cfg["dataset"] = ds
                    rec = run_active_learning_comparison(
                        config=cfg,
                        n_estimators=int(ne),
                        max_depth=int(md),
                        seed=int(seed),
                        methods=methods,
                        results_dir=experiment_dir,
                        run_id=run_id,
                    )
                    all_records.append(rec)

    # Aggregate and save
    summary = aggregate_runs(all_records)
    out_summary = Path(results_dir) / "summary.json"
    with open(out_summary, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {out_summary}")

def gen_all_reports(roots=None):
    if roots is None:
        roots = ["Results/Regression/ActiveLearning/", "Results/Classification/ActiveLearning/"]

    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            for filename in filenames:
                if filename.endswith("run0.json"):
                    # Extract dataset name from filename structure
                    # <dataset>_est<number>_depth<number>_run0.json
                    dataset = filename.split("_est")[0]
                    folder = dirpath
                    logger.info(f"Generating report for {folder}...")
                    generate_dataset_report_by_params(dataset, folder)
                    break

def aggregate_all_reports(roots=None):
    if roots is None:
        roots = ["Results/Regression/ActiveLearning/", "Results/Classification/ActiveLearning/"]

    # Process each root directory
    for root in roots:
        # Initialize or load master results
        all_results_file = f"{root}/all_results.csv"
        df_all = pd.DataFrame(columns=['parent_folder', 'dataset', 'n_estimators', 'depth', 'method',
                                       'AULC (0–100%)', 'AULC (0–25%)', 'AULC (25–75%)','AULC (75–100%)', 'Best-by-Val', 'Best-by-Val(Test)', 'Selection Time'])

        for dirpath, _, filenames in os.walk(root):
            for filename in filenames:
                if filename.endswith("_table.csv"):
                    # Extract metadata from filename
                    parts = filename.split("_table.csv")[0].split("_est")
                    dataset = parts[0]
                    est_depth_parts = parts[1].split("_depth")
                    n_estimators = int(est_depth_parts[0])
                    depth = int(est_depth_parts[1])

                    # Load results table
                    dfr = pd.read_csv(Path(dirpath) / filename)

                    # Add records with metadata
                    parent_folder = str(Path(dirpath).relative_to(root))
                    logger.info(f"Aggregating {filename} in {parent_folder}...")
                    for _, row in dfr.iterrows():
                        new_row = {
                            'parent_folder': parent_folder,
                            'dataset': dataset,
                            'n_estimators': n_estimators,
                            'depth': depth,
                            'method': row['method'],
                            'AULC (0–100%)': row['AULC (0–100%)'],
                            'AULC (0–25%)': row['AULC (0–25%)'],
                            'AULC (25–75%)': row['AULC (25–75%)'],
                            'AULC (75–100%)': row['AULC (75–100%)'],
                            'Best-by-Val': row['Best-by-Val'],
                            'Best-by-Val(Test)': row['Best-by-Val(Test)'],
                            'Selection Time': row['Selection Time']
                        }
                        df_all = pd.concat([df_all, pd.DataFrame([new_row])], ignore_index=True)

        # Save updated results
        df_all.to_csv(all_results_file, index=False)


if __name__ == "__main__":
    logger = utils.setup_logging(name='active_learning_experiments')
    run_experiments('config_example_regression.json')

    # Aggregate all experiment results

    # results_dir = "Results/Regression/ActiveLearning/"
    # roots = [results_dir]
    # gen_all_reports(roots)
    # aggregate_all_reports(roots)

    print('Done :]')
