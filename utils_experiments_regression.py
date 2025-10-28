"""
TDS Regression Utilities
========================
Utilities for:
1) Selective regression via risk–coverage curves + AURC using a difficulty score (e.g., TDS).
2) TDS-Mondrian split conformal prediction: per-TDS-bin interval calibration & prediction.
"""

from __future__ import annotations

import json
import os
import glob
from copy import deepcopy
from datetime import datetime
from dataclasses import dataclass, asdict
import time
from pathlib import Path

import numpy as np
from typing import Tuple, Dict, Optional, Sequence, Callable, Any, List

import pandas as pd

from difficulty_regression import compute_difficulty_baselines, calc_difficulty_metrics
from utils import gen_all_for_dataset, setup_logging


# -------------------------------
# 1) Risk–Coverage + AURC
# -------------------------------

def risk_coverage_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tds: np.ndarray,
    metric: str = "mse",
    accept_from: str = "easy_first",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute risk–coverage curve by thresholding a difficulty score (TDS).
    By default, accepts from lowest TDS (easiest) upward.

    Parameters
    ----------
    y_true : (n,) array
    y_pred : (n,) array
    tds    : (n,) array, higher means harder
    metric : "mse" or "mae"
    accept_from : "easy_first" or "hard_first"
        - "easy_first": sort by ascending TDS and grow the accepted set.
        - "hard_first": sort by descending TDS.

    Returns
    -------
    coverage : (n,) array in (0,1]
    risk     : (n,) array, cumulative risk on the accepted subset
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tds = np.asarray(tds, dtype=float)
    assert y_true.shape == y_pred.shape == tds.shape

    if metric.lower() == "mse":
        err = (y_true - y_pred) ** 2
    elif metric.lower() == "mae":
        err = np.abs(y_true - y_pred)
    else:
        raise ValueError("metric must be 'mse' or 'mae'")

    if accept_from == "easy_first":
        order = np.argsort(tds)  # low TDS first
    elif accept_from == "hard_first":
        order = np.argsort(-tds) # high TDS first
    else:
        raise ValueError("accept_from must be 'easy_first' or 'hard_first'")

    err_sorted = err[order]
    cum_err = np.cumsum(err_sorted)
    idx = np.arange(1, len(err_sorted) + 1, dtype=float)

    coverage = idx / len(err_sorted)
    risk = cum_err / idx
    return coverage, risk


def aurc(coverage: np.ndarray, risk: np.ndarray) -> float:
    """
    Area Under the Risk–Coverage curve (AURC) using trapezoidal integration.

    Lower is better when risk is MSE/MAE.
    """
    coverage = np.asarray(coverage, dtype=float)
    risk = np.asarray(risk, dtype=float)
    assert coverage.ndim == risk.ndim == 1 and coverage.shape[0] == risk.shape[0]
    # Ensure sorted by coverage
    order = np.argsort(coverage)
    c = coverage[order]
    r = risk[order]
    return float(np.trapz(r, c))


def normalized_aurc(
    coverage: np.ndarray,
    risk: np.ndarray,
    *,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    loss: str = "mse",
) -> Dict[str, float]:
    """
    Return AURC together with normalization against the accept-all baseline.

    Baseline rectangle R_full := mean(loss(y_true, y_pred)).
    We then report:
      - saved      = R_full - AURC
      - normalized = saved / R_full   (aka NAURC, larger is better)

    If y_true/y_pred are omitted, we approximate R_full by risk at full coverage.
    """
    auc = float(np.trapz(np.asarray(risk, float), np.asarray(coverage, float)))

    if y_true is not None and y_pred is not None:
        y_true = np.asarray(y_true, float)
        y_pred = np.asarray(y_pred, float)
        if loss == "mse":
            per = (y_true - y_pred) ** 2
        elif loss == "mae":
            per = np.abs(y_true - y_pred)
        else:
            raise ValueError("loss must be 'mse' or 'mae'")
        r_full = float(np.mean(per))
    else:
        r_full = float(np.asarray(risk, float)[-1])

    saved = r_full - auc
    norm = saved / r_full if r_full > 0 else np.nan
    return {"aurc": auc, "r_full": r_full, "saved": float(saved), "normalized": float(norm)}


# ------------------------------------------
# 2) TDS-Mondrian Split Conformal (Regression)
# ------------------------------------------

def _conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """
    Split conformal quantile with finite-sample correction.
    Uses the (ceil((n+1)*(1-alpha))/n)-quantile of residuals, as is standard.

    Parameters
    ----------
    residuals : (n,) absolute residuals on calibration set
    alpha : miscoverage rate in (0,1)

    Returns
    -------
    q : nonconformity quantile
    """
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0:
        return np.nan
    # Ensure sorted for reproducibility
    r_sorted = np.sort(r)
    q_level = np.ceil((n + 1) * (1.0 - alpha)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    return float(np.quantile(r_sorted, q_level, method="higher"))


def tds_mondrian_calibrate(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    tds_cal: np.ndarray,
    alpha: float = 0.1,
    K: int = 5,
    min_bin: int = 20,
) -> Dict[str, np.ndarray]:
    """
    Calibrate per-TDS-bin conformal radii (Mondrian by TDS).

    Parameters
    ----------
    y_cal, yhat_cal : (n_cal,) arrays, calibration targets and predictions
    tds_cal         : (n_cal,) TDS values for calibration points
    alpha           : target miscoverage (e.g., 0.1 for 90% coverage)
    K               : number of TDS quantile bins
    min_bin         : if a bin has < min_bin points, we back off to the global radius

    Returns
    -------
    A dict with keys:
        'bin_edges' : (K+1,) TDS quantile edges used for binning
        'q_bins'    : (K,) conformal radii per bin
        'counts'    : (K,) number of cal points per bin
        'q_global'  : scalar global conformal radius
    """
    y_cal = np.asarray(y_cal, dtype=float)
    yhat_cal = np.asarray(yhat_cal, dtype=float)
    tds_cal = np.asarray(tds_cal, dtype=float)
    assert y_cal.shape == yhat_cal.shape == tds_cal.shape

    residuals = np.abs(y_cal - yhat_cal)
    # Global radius (fallback)
    q_global = _conformal_quantile(residuals, alpha=alpha)

    # Build quantile bins on TDS
    # We include both endpoints, with rightmost bin closed to include max.
    quantiles = np.linspace(0.0, 1.0, K + 1)
    bin_edges = np.quantile(tds_cal, quantiles)

    q_bins = np.full(K, np.nan, dtype=float)
    counts = np.zeros(K, dtype=int)

    # Assign to bins: bin k is [edge_k, edge_{k+1}) except the last: [edge_{K-1}, edge_K]
    for k in range(K):
        lo = bin_edges[k]
        hi = bin_edges[k + 1]
        if k < K - 1:
            m = (tds_cal >= lo) & (tds_cal < hi)
        else:
            m = (tds_cal >= lo) & (tds_cal <= hi)
        rk = residuals[m]
        counts[k] = rk.size
        if rk.size >= min_bin:
            q_bins[k] = _conformal_quantile(rk, alpha=alpha)
        else:
            q_bins[k] = q_global

    return {
        "bin_edges": bin_edges,
        "q_bins": q_bins,
        "counts": counts,
        "q_global": q_global,
    }


def tds_mondrian_predict(
    yhat_test: np.ndarray,
    tds_test: np.ndarray,
    calib: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Produce prediction intervals using TDS-Mondrian calibration output.

    Parameters
    ----------
    yhat_test : (n_test,) predictions
    tds_test  : (n_test,) TDS values
    calib     : dict returned by tds_mondrian_calibrate

    Returns
    -------
    lower, upper : (n_test,), (n_test,) interval bounds
    """
    yhat_test = np.asarray(yhat_test, dtype=float)
    tds_test = np.asarray(tds_test, dtype=float)

    edges = np.asarray(calib["bin_edges"], dtype=float)
    q_bins = np.asarray(calib["q_bins"], dtype=float)
    K = q_bins.shape[0]

    # Bin lookup
    # For each t, find index such that edges[k] <= t < edges[k+1] (or <= last)
    idx = np.searchsorted(edges[1:-1], tds_test, side="right")
    idx = np.clip(idx, 0, K - 1)
    q = q_bins[idx]

    lower = yhat_test - q
    upper = yhat_test + q
    return lower, upper


# -------------------
# Evaluation helpers
# -------------------

def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    tds: Optional[np.ndarray] = None,
    n_bins: int = 10,
) -> Dict[str, object]:
    """
    Compute marginal coverage, average width, and (optionally) per-TDS-bin coverage.

    Returns
    -------
    {
      'marginal_coverage': float,
      'avg_width': float,
      'bin_edges': (n_bins+1,) or None,
      'bin_coverage': (n_bins,) or None,
      'bin_counts': (n_bins,) or None
    }
    """
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    assert y_true.shape == lower.shape == upper.shape

    covered = (y_true >= lower) & (y_true <= upper)
    width = (upper - lower)

    out = {
        "marginal_coverage": float(np.mean(covered)),
        "avg_width": float(np.mean(width)),
        "bin_edges": None,
        "bin_coverage": None,
        "bin_counts": None,
        "bin_hits": None,
        "bin_avg_width": None,
    }

    if tds is not None:
        tds = np.asarray(tds, dtype=float)
        assert tds.shape == y_true.shape
        edges = np.quantile(tds, np.linspace(0.0, 1.0, n_bins + 1))
        cov_bins = np.zeros(n_bins, dtype=float)
        cnt_bins = np.zeros(n_bins, dtype=int)
        hits_bins = np.zeros(n_bins, dtype=int)
        w_bins = np.zeros(n_bins, dtype=float)
        for k in range(n_bins):
            lo = edges[k]
            hi = edges[k + 1]
            if k < n_bins - 1:
                m = (tds >= lo) & (tds < hi)
            else:
                m = (tds >= lo) & (tds <= hi)
            cnt = int(np.sum(m))
            cnt_bins[k] = cnt
            if cnt > 0:
                cov_bins[k] = float(np.mean(covered[m]))
                hits_bins[k] = int(np.sum(covered[m]))
                w_bins[k] = float(np.mean(width[m]))
            else:
                cov_bins[k] = np.nan
                hits_bins[k] = 0
                w_bins[k] = np.nan
        out.update({
            "bin_edges": edges,
            "bin_coverage": cov_bins,
            "bin_counts": cnt_bins,
            "bin_hits": hits_bins,
            "bin_avg_width": w_bins,
        })

    return out



# =====================================================
# 3) Quantile & Variance Baselines for Selective/CP
# =====================================================
from sklearn.ensemble import RandomForestRegressor
import warnings

class QRFWrapper:
    """
    Simplified Quantile Random Forest (built on sklearn RandomForestRegressor).
    - Fits RF; records training y per leaf in each tree.
    - At predict, pools the per-leaf y's across trees and takes empirical quantiles.
    """
    def __init__(self, rf_params: Optional[dict] = None, random_state: int = 0):
        self.rf_params = rf_params or dict(
            n_estimators=200, max_depth=None, min_samples_leaf=1,
            bootstrap=True, n_jobs=-1, random_state=random_state
        )
        self.rf = RandomForestRegressor(**self.rf_params)
        self._leaf_to_values = None
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QRFWrapper":
        self.rf.fit(X, y)
        self._leaf_to_values = []
        train_leaves_all = [est.apply(X) for est in self.rf.estimators_]
        y = np.asarray(y, dtype=float)
        for leaves in train_leaves_all:
            d = {}
            order = np.argsort(leaves)
            leaves_sorted = leaves[order]
            y_sorted = y[order]
            uniq, start_idx = np.unique(leaves_sorted, return_index=True)
            idx_bounds = np.r_[start_idx, [len(leaves_sorted)]]
            for u, s, e in zip(uniq, idx_bounds[:-1], idx_bounds[1:]):
                d[int(u)] = y_sorted[s:e].copy()
            self._leaf_to_values.append(d)
        self._fitted = True
        return self

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("QRFWrapper not fitted.")
        return self.rf.predict(X)

    def predict_quantiles(self, X: np.ndarray, quantiles: Sequence[float]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("QRFWrapper not fitted.")
        quantiles = np.asarray(quantiles, dtype=float)
        if np.any((quantiles < 0) | (quantiles > 1)):
            raise ValueError("quantiles must be in [0,1].")

        test_leaves_all = [est.apply(X) for est in self.rf.estimators_]
        n = X.shape[0]
        Q = np.full((n, quantiles.size), np.nan, dtype=float)
        for i in range(n):
            vals_list = []
            for t, leaves in enumerate(test_leaves_all):
                leaf_id = int(leaves[i])
                arr = self._leaf_to_values[t].get(leaf_id, None)
                if arr is not None and arr.size > 0:
                    vals_list.append(arr)
            if len(vals_list) == 0:
                preds = np.array([est.predict(X[i:i+1])[0] for est in self.rf.estimators_], dtype=float)
                for j, q in enumerate(quantiles):
                    Q[i, j] = np.quantile(preds, q)
            else:
                pooled = np.concatenate(vals_list)
                for j, q in enumerate(quantiles):
                    Q[i, j] = np.quantile(pooled, q)
        return Q

    def predict_interval(self, X: np.ndarray, q_low=0.05, q_high=0.95) -> Tuple[np.ndarray, np.ndarray]:
        Q = self.predict_quantiles(X, [q_low, q_high])
        return Q[:, 0], Q[:, 1]


from sklearn.ensemble import GradientBoostingRegressor

class QuantileGBMWrapper:
    """
    Practical 'quantile-XGB' fallback using sklearn GradientBoostingRegressor with loss='quantile'.
    Fits lower/upper heads and a mean head.
    """
    def __init__(self, params_low: Optional[dict] = None, params_high: Optional[dict] = None, params_mean: Optional[dict] = None, random_state: int = 0):
        base = dict(n_estimators=300, max_depth=3, learning_rate=0.05, min_samples_leaf=3, random_state=random_state)
        self.low = GradientBoostingRegressor(loss="quantile", alpha=0.05, **(params_low or base))
        self.high = GradientBoostingRegressor(loss="quantile", alpha=0.95, **(params_high or base))
        self.mean = GradientBoostingRegressor(loss="squared_error", **(params_mean or base))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileGBMWrapper":
        self.low.fit(X, y)
        self.high.fit(X, y)
        self.mean.fit(X, y)
        return self

    def predict_interval(self, X: np.ndarray, q_low=0.05, q_high=0.95) -> Tuple[np.ndarray, np.ndarray]:
        if abs(q_low - self.low.alpha) > 1e-6 or abs(q_high - self.high.alpha) > 1e-6:
            warnings.warn("Requested quantiles differ from fitted alphas; wrapper assumes fixed alphas.")
        lo = self.low.predict(X)
        hi = self.high.predict(X)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        return self.mean.predict(X)


def bootstrap_ensemble_variance(
    model_ctor: Callable[[], Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    n_models: int = 8,
    sample_frac: float = 1.0,
    random_state: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    rng = np.random.RandomState(random_state)
    n = X_train.shape[0]
    m = max(1, int(round(sample_frac * n)))

    preds = []
    models = []
    for b in range(n_models):
        idx = rng.randint(0, n, size=m)
        model = model_ctor()
        model.fit(X_train[idx], y_train[idx])
        models.append(model)
        preds.append(model.predict(X_eval).reshape(-1, 1))
    P = np.hstack(preds)
    mean_pred = P.mean(axis=1)
    var_pred = P.var(axis=1, ddof=1) if n_models > 1 else np.zeros(X_eval.shape[0])
    return mean_pred, var_pred, models


# ---------------------------
# CQR (Conformalized Quantile)
# ---------------------------

def cqr_conformalize(
    y_cal: np.ndarray,
    qlow_cal: np.ndarray,
    qhigh_cal: np.ndarray,
    alpha: float = 0.1,
) -> float:
    s = np.maximum(qlow_cal - y_cal, y_cal - qhigh_cal)
    s = np.maximum(s, 0.0)
    n = s.size
    if n == 0:
        return 0.0
    s_sorted = np.sort(s)
    q_level = np.ceil((n + 1) * (1.0 - alpha)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    return float(np.quantile(s_sorted, q_level, method="higher"))


def cqr_predict(
    qlow_test: np.ndarray,
    qhigh_test: np.ndarray,
    qhat: float,
) -> Tuple[np.ndarray, np.ndarray]:
    lower = qlow_test - qhat
    upper = qhigh_test + qhat
    return np.minimum(lower, upper), np.maximum(lower, upper)

# ---------------------------------------
# One-shot pipeline (CLI-friendly runner)
# ---------------------------------------
@dataclass
class RunMeta:
    dataset: str
    seed: int
    n_estimators: int
    max_depth: int
    alpha: float
    q_low: float
    q_high: float
    timestamp: str


def _to_list(a: Optional[np.ndarray]) -> Optional[List[float]]:
    if a is None:
        return None
    return np.asarray(a).tolist()

def run_all_for_dataset(
    X_train: Optional[np.ndarray],
    y_train: np.ndarray,
    X_cal: Optional[np.ndarray],
    y_cal: np.ndarray,
    X_test: Optional[np.ndarray],
    y_test: np.ndarray,
    yhat_train: Optional[np.ndarray],
    yhat_cal: Optional[np.ndarray],
    yhat_test: Optional[np.ndarray],
    tds_train: np.ndarray,
    tds_cal: np.ndarray,
    tds_test: np.ndarray,
    *,
    meta: RunMeta,
    outdir: str,
    random_state: int = 0,
) -> str:
    """
    Computes selection RC curves and CP diagnostics, then **writes a single JSON**
    file containing everything needed for later reporting. Returns the path.
    """
    os.makedirs(outdir, exist_ok=True)

    t_run0 = time.perf_counter()
    timing = {"model_fit_sec": 0.0, "selection": {}, "conformal": {}}

    need_model = (yhat_train is None or yhat_cal is None or yhat_test is None)
    if need_model:
        raise ValueError("Need to provide yhat_* to compute selection.")

    # Difficulty scores
    diff_scores = compute_difficulty_baselines(X_test, y_test, random_state=random_state)
    diff_scores['TDS'] = tds_test
    err = (y_test - yhat_test) ** 2
    diff = calc_difficulty_metrics('NA', diff_scores, err)
    diff.drop('dataset', axis=1, inplace=True)
    diff = diff.set_index("method")[["pearson", "spearman"]].to_dict(orient="index")

    # --- Selective regression (use yhat_test for risk on ALL orderings) ---
    selection = {"r_full_mse": float(np.mean((y_test - yhat_test) ** 2)), "methods": {}, "downsampled": {}}

    # TDS ordering
    t0 = time.perf_counter()
    cov_tds, risk_tds = risk_coverage_curve(y_test, yhat_test, tds_test, metric="mse", accept_from="easy_first")
    stats_tds = normalized_aurc(cov_tds, risk_tds, y_true=y_test, y_pred=yhat_test, loss="mse")
    # stats only (curves saved in 'downsampled')
    selection["methods"]["TDS"] = {**stats_tds}
    # 10-point (10%,...,100%) downsample for lightweight summaries
    _grid10 = np.linspace(0.1, 1.0, 10)
    _ds_risk = _interp_curve(cov_tds, risk_tds, _grid10)
    selection["downsampled"]["TDS"] = {"coverage": _grid10.tolist(), "risk": _ds_risk.tolist()}
    timing["selection"]["TDS"] = time.perf_counter() - t0

    if X_train is not None and X_test is not None:
        # QRF width baseline (includes fit + predict)
        t0 = time.perf_counter()
        qrf = QRFWrapper(random_state=random_state).fit(X_train, y_train)
        lo_qrf, hi_qrf = qrf.predict_interval(X_test, meta.q_low, meta.q_high)
        width_qrf = (hi_qrf - lo_qrf)
        cov_qrf, risk_qrf = risk_coverage_curve(y_test, yhat_test, width_qrf, metric="mse", accept_from="easy_first")
        stats_qrf = normalized_aurc(cov_qrf, risk_qrf, y_true=y_test, y_pred=yhat_test, loss="mse")
        selection["methods"]["QRF_width"] = {**stats_qrf}
        _ds_risk = _interp_curve(cov_qrf, risk_qrf, _grid10)
        selection["downsampled"]["QRF_width"] = {"coverage": _grid10.tolist(), "risk": _ds_risk.tolist()}
        timing["selection"]["QRF_width"] = time.perf_counter() - t0

        # Ensemble variance baseline (bootstrap mini‑ensemble)
        t0 = time.perf_counter()
        def ctor():
            return RandomForestRegressor(n_estimators=meta.n_estimators, max_depth=meta.max_depth, min_samples_leaf=2, n_jobs=-1)
        _, var_pred, _ = bootstrap_ensemble_variance(ctor, X_train, y_train, X_test, n_models=8, random_state=random_state)
        cov_var, risk_var = risk_coverage_curve(y_test, yhat_test, var_pred, metric="mse", accept_from="easy_first")
        stats_var = normalized_aurc(cov_var, risk_var, y_true=y_test, y_pred=yhat_test, loss="mse")
        selection["methods"]["Ensemble_variance"] = {**stats_var}
        _ds_risk = _interp_curve(cov_var, risk_var, _grid10)
        selection["downsampled"]["Ensemble_variance"] = {"coverage": _grid10.tolist(), "risk": _ds_risk.tolist()}
        timing["selection"]["Ensemble_variance"] = time.perf_counter() - t0

    # --- Conformal prediction diagnostics ---
    conformal: Dict[str, Any] = {"alpha": meta.alpha, "n_cal": int(y_cal.shape[0]), "methods": {}}

    # Vanilla CP
    t0 = time.perf_counter()
    q_global = _conformal_quantile(np.abs(y_cal - yhat_cal), alpha=meta.alpha)
    lo_v, hi_v = yhat_test - q_global, yhat_test + q_global
    met_v = interval_metrics(y_test, lo_v, hi_v, tds=tds_test, n_bins=10)
    conformal["methods"]["vanilla"] = {
        "marginal_coverage": met_v["marginal_coverage"],
        "avg_width": met_v["avg_width"],
        "bin_edges": _to_list(met_v["bin_edges"]),
        "bin_coverage": _to_list(met_v["bin_coverage"]),
        "bin_counts": _to_list(met_v["bin_counts"]),
        "bin_hits": _to_list(met_v["bin_hits"]),
        "bin_avg_width": _to_list(met_v["bin_avg_width"]),
        "time_sec": time.perf_counter() - t0,
     }
    timing["conformal"]["vanilla"] = conformal["methods"]["vanilla"]["time_sec"]

    # TDS‑Mondrian
    t0 = time.perf_counter()
    calib = tds_mondrian_calibrate(y_cal, yhat_cal, tds_cal, alpha=meta.alpha, K=10, min_bin=20)
    lo_m, hi_m = tds_mondrian_predict(yhat_test, tds_test, calib)
    met_m = interval_metrics(y_test, lo_m, hi_m, tds=tds_test, n_bins=10)
    conformal["methods"]["tds_mondrian"] = {
        "marginal_coverage": met_m["marginal_coverage"],
        "avg_width": met_m["avg_width"],
        "bin_edges": _to_list(met_m["bin_edges"]),
        "bin_coverage": _to_list(met_m["bin_coverage"]),
        "bin_counts": _to_list(met_m["bin_counts"]),
        "bin_hits": _to_list(met_m["bin_hits"]),
        "bin_avg_width": _to_list(met_m["bin_avg_width"]),
        "time_sec": time.perf_counter() - t0,
    }
    timing["conformal"]["tds_mondrian"] = conformal["methods"]["tds_mondrian"]["time_sec"]

    # Feature-Mondrian (bins of yhat)
    t0 = time.perf_counter()
    bins_yhat = np.quantile(yhat_cal, np.linspace(0, 1, 11))
    res = np.abs(y_cal - yhat_cal)
    q_bins = []
    for k in range(10):
        lo, hi = bins_yhat[k], bins_yhat[k+1]
        mask = (yhat_cal >= lo) & (yhat_cal < hi if k < 9 else yhat_cal <= hi)
        rk = res[mask]
        q_bins.append(_conformal_quantile(rk, alpha=meta.alpha) if rk.size >= 20 else q_global)
    q_bins = np.array(q_bins)
    idx = np.searchsorted(bins_yhat[1:-1], yhat_test, side="right")
    idx = np.clip(idx, 0, 9)
    qf = q_bins[idx]
    lo_f, hi_f = yhat_test - qf, yhat_test + qf
    met_f = interval_metrics(y_test, lo_f, hi_f, tds=tds_test, n_bins=10)
    conformal["methods"]["feature_mondrian"] = {
        "marginal_coverage": met_f["marginal_coverage"],
        "avg_width": met_f["avg_width"],
        "bin_edges": _to_list(met_f["bin_edges"]),
        "bin_coverage": _to_list(met_f["bin_coverage"]),
        "bin_counts": _to_list(met_f["bin_counts"]),
        "bin_hits": _to_list(met_f["bin_hits"]),
        "bin_avg_width": _to_list(met_f["bin_avg_width"]),
        "time_sec": time.perf_counter() - t0,
    }
    timing["conformal"]["feature_mondrian"] = conformal["methods"]["feature_mondrian"]["time_sec"]

    # Optional CQR (requires X_* provided)
    if X_train is not None and X_cal is not None and X_test is not None:
        t0 = time.perf_counter()
        qgbm = QuantileGBMWrapper(random_state=random_state).fit(X_train, y_train)
        ql_cal, qh_cal = qgbm.low.predict(X_cal), qgbm.high.predict(X_cal)
        ql_cal2, qh_cal2 = np.minimum(ql_cal, qh_cal), np.maximum(ql_cal, qh_cal)
        qhat = cqr_conformalize(y_cal, ql_cal2, qh_cal2, alpha=meta.alpha)
        ql_test, qh_test = qgbm.low.predict(X_test), qgbm.high.predict(X_test)
        ql_test2, qh_test2 = np.minimum(ql_test, qh_test), np.maximum(ql_test, qh_test)
        lo_cqr, hi_cqr = cqr_predict(ql_test2, qh_test2, qhat)
        met_cqr = interval_metrics(y_test, lo_cqr, hi_cqr, tds=tds_test, n_bins=10)
        conformal["methods"]["cqr_quantile_gbm"] = {
            "marginal_coverage": met_cqr["marginal_coverage"],
            "avg_width": met_cqr["avg_width"],
            "bin_edges": _to_list(met_cqr["bin_edges"]),
            "bin_coverage": _to_list(met_cqr["bin_coverage"]),
            "bin_counts": _to_list(met_cqr["bin_counts"]),
            "bin_hits": _to_list(met_cqr["bin_hits"]),
            "bin_avg_width": _to_list(met_cqr["bin_avg_width"]),
            "time_sec": time.perf_counter() - t0,
        }
        timing["conformal"]["cqr_quantile_gbm"] = conformal["methods"]["cqr_quantile_gbm"]["time_sec"]

    # Build record and dump JSON
    record = {
        "meta": asdict(meta),
        "difficulty": diff,
        "selection": selection,
        "conformal": conformal,
        "timing": {**timing, "total_run_sec": time.perf_counter() - t_run0},
    }

    json_path = os.path.join(outdir, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(record, f, indent=2)
    return json_path


# ---------------------------------------
# Experiment loop (over dataset/trees/depth/seeds)
# ---------------------------------------

def run_experiments(config_override=None):
    logger.info("Starting CP / Selection comparison")

    base = json.load(open('config_example_regression.json'))
    # Override config by config_override
    if config_override is not None:
        base.update(config_override)

    datasets = base.get("datasets") or [base.get("dataset", "california_housing")]
    n_estimators_list = base.get("n_estimators", [100, 300, 1000])
    max_depths = base.get("max_depths", [6])

    # Seeds for repeated holdouts
    repeats = base.get("repeats", 5)
    rng = np.random.RandomState(base.get("random_state", 42))
    seeds = rng.randint(0, 2**31 - 1, size=repeats).tolist()

    base_outdir = base.get("results_dir", "./Results/Regression/Utils")

    for ds in datasets:
        for ne in n_estimators_list:
            for md in max_depths:
                for i, seed in enumerate(seeds):
                    logger.info(f"Evaluating {ds} with n_estimators={ne}, max_depth={md}, seed={seed} (repeat {i+1}/{repeats})…")
                    cfg = deepcopy(base)
                    cfg["dataset"] = ds
                    cfg["random_state"] = seed
                    cfg["n_estimators"] = ne
                    cfg["max_depth"] = md

                    data = gen_all_for_dataset(ds, task='regression', config=cfg)

                    def get(name):
                        return data[name] if name in data.keys() else None

                    X_train = get("X_train"); y_train = get("y_train")
                    X_cal   = get("X_cal");   y_cal   = get("y_cal")
                    X_test  = get("X_test");  y_test  = get("y_test")

                    yhat_train = get("y_hat_train"); yhat_cal = get("y_hat_cal"); yhat_test = get("y_hat_test")
                    tds_train  = get("tds_train"); tds_cal = get("tds_cal"); tds_test = get("tds_test")

                    if any(v is None for v in [y_train, y_cal, y_test, tds_train, tds_cal, tds_test]):
                        raise SystemExit("NPZ must contain y_train, y_cal, y_test, tds_train, tds_cal, tds_test. Optionally X_* and yhat_* for richer baselines.")

                    run_outdir = os.path.join(base_outdir, ds, f"est{ne}_depth{md}", f"seed_{seed}")
                    meta = RunMeta(dataset=ds, seed=seed, n_estimators=ne, max_depth=md,
                                   alpha=base.get("alpha", 0.1), q_low=base.get("q_low", 0.05), q_high=base.get("q_high", 0.95),
                                   timestamp=datetime.now().isoformat(timespec='seconds'))

                    _ = run_all_for_dataset(
                        X_train, y_train, X_cal, y_cal, X_test, y_test,
                        yhat_train, yhat_cal, yhat_test,
                        tds_train, tds_cal, tds_test,
                        meta=meta,
                        outdir=run_outdir,
                        random_state=seed,
                    )


# ---------------------------------------
# 4) Reporting: aggregate by (dataset, trees, depth)
# ---------------------------------------

def _interp_curve(cov: Sequence[float], risk: Sequence[float], grid: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov, float); risk = np.asarray(risk, float)
    # Ensure strictly increasing coverage for interp
    eps = 1e-9
    cov = np.clip(cov, 0, 1)
    cov[1:] = np.maximum(cov[1:], np.maximum.accumulate(cov[:-1] + eps))
    return np.interp(grid, cov, risk, left=risk[0], right=risk[-1])

def generate_dataset_report_by_params(base_outdir: str, dataset: str, *, coverage_points: int = 200) -> None:
    """
    For every (n_estimators, max_depth) configuration under `<base_outdir>/<dataset>`:
      • Read all `metrics.json` from all seeds (runs) for that configuration
      • Build CSVs and plots for Selection (RC/AURC) and Conformal Prediction
      • Build a Difficulty summary CSV (mean ± 95% CI for pearson/spearman)
      • All plots show MEAN lines with 95% CI ribbons; CSVs include CI columns

    Files written per configuration into:
      <base_outdir>/<dataset>/est{ne}_depth{md}/report/
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    def _ci95_normal(mean: np.ndarray, std: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        # mean ± 1.96 * std/sqrt(n); if n<=1, CI degenerates to mean
        if n <= 1:
            return mean, mean
        se = std / np.sqrt(max(n, 1))
        delta = 1.96 * se
        return mean - delta, mean + delta

    def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
        if n <= 0:
            return (np.nan, np.nan)
        p = k / n
        denom = 1.0 + (z**2) / n
        center = (p + (z**2) / (2 * n)) / denom
        margin = z * np.sqrt((p * (1 - p) + (z**2) / (4 * n)) / n) / denom
        return (max(0.0, center - margin), min(1.0, center + margin))

    # Gather runs per (n_estimators, max_depth)
    groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    pattern = os.path.join(base_outdir, dataset, "**", "metrics.json")
    for path in glob.glob(pattern, recursive=True):
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        md = rec.get("meta", {})
        key = (int(md.get("n_estimators", -1)), int(md.get("max_depth", -1)))
        groups.setdefault(key, []).append(rec)

    if not groups:
        print(f"No metrics.json files found under {os.path.join(base_outdir, dataset)}")
        return

    TARGET_COV = 0.9  # for MACE

    for (ne, md), runs in groups.items():
        rep_dir = os.path.join(base_outdir, dataset, f"est{ne}_depth{md}", "report")
        os.makedirs(rep_dir, exist_ok=True)

        # ======================
        # Selection aggregation
        # ======================
        methods_sel = sorted({m for r in runs for m in r["selection"]["methods"].keys()})
        grid = np.linspace(1.0/1000, 1.0, coverage_points)
        rows_sel = []
        curves_store = {m: [] for m in methods_sel}

        for r in runs:
            for m in methods_sel:
                sm = r["selection"]["methods"].get(m)
                if sm is None:
                    continue
                rows_sel.append({
                    "method": m,
                    "aurc": sm["aurc"],
                    "naurc": sm["normalized"],
                    "saved": sm["saved"],
                    "r_full": sm["r_full"],
                })
                ds = r["selection"].get("downsampled", {}).get(m)
                if ds is not None:
                    cov, risk = ds["coverage"], ds["risk"]
                    curves_store[m].append(_interp_curve(cov, risk, grid))

        # Per‑method AURC/NAURC summaries with 95% CI (normal approx)
        df_sel = pd.DataFrame(rows_sel)
        sel_summary_rows = []
        for m in methods_sel:
            sub = df_sel[df_sel["method"] == m]
            if len(sub) == 0:
                continue
            n = len(sub)
            for col in ["aurc", "naurc", "saved", "r_full"]:
                mu = sub[col].mean()
                sd = sub[col].std(ddof=1) if n > 1 else 0.0
                lo, hi = _ci95_normal(np.array([mu]), np.array([sd]), n)
                sel_summary_rows.append({
                    "method": m,
                    "metric": col,
                    "mean": mu,
                    "std": sd,
                    "n": n,
                    "ci95_low": float(lo[0]),
                    "ci95_high": float(hi[0]),
                })
        sel_summary = pd.DataFrame(sel_summary_rows)
        sel_summary.to_csv(os.path.join(rep_dir, "selection_summary.csv"), index=False)

        # RC curves: mean ± 95% CI across runs
        curve_rows = []
        for m, mats in curves_store.items():
            if not mats:
                continue
            M = np.vstack(mats)
            mean = M.mean(axis=0)
            std = M.std(axis=0, ddof=1) if M.shape[0] > 1 else np.zeros_like(mean)
            lo, hi = _ci95_normal(mean, std, M.shape[0])
            curve_rows.append(pd.DataFrame({
                "coverage": grid,
                "method": m,
                "risk_mean": mean,
                "risk_ci95_low": lo,
                "risk_ci95_high": hi,
                "n_runs": M.shape[0],
            }))
        if curve_rows:
            df_curves = pd.concat(curve_rows, ignore_index=True)
            df_curves.to_csv(os.path.join(rep_dir, "rc_curves_mean_ci.csv"), index=False)

            # Plot: mean + 95% CI ribbon
            plt.figure()
            for m in methods_sel:
                sub = df_curves[df_curves["method"] == m]
                if sub.empty:
                    continue
                # Uncomment to show CI
                # plt.fill_between(sub["coverage"], sub["risk_ci95_low"], sub["risk_ci95_high"], alpha=0.2)
                plt.plot(sub["coverage"], sub["risk_mean"], label=m)
            plt.xlabel("Coverage"); plt.ylabel("Risk")
            # Uncomment to add title
            # plt.title(f"{dataset} — RC mean±95%CI (est={ne}, depth={md})")
            plt.legend(); plt.savefig(os.path.join(rep_dir, "rc_curves_mean_ci.png"), bbox_inches="tight", dpi=180); plt.close()

        # ======================
        # Conformal aggregation
        # ======================
        methods_cp = sorted({m for r in runs for m in r["conformal"]["methods"].keys()})

        # Marginal coverage & width (pooled binomial CI for coverage; normal CI for width)
        marg_rows = []
        for m in methods_cp:
            hits_total = 0
            n_total = 0
            widths = []
            for r in runs:
                cm = r["conformal"]["methods"].get(m)
                if cm is None:
                    continue
                # Pool hits & counts across deciles when available
                if cm.get("bin_hits") is not None and cm.get("bin_counts") is not None:
                    hits_total += int(np.nansum(cm["bin_hits"]))
                    n_total += int(np.nansum(cm["bin_counts"]))
                else:
                    # Fallback: reconstruct from marginal_coverage and decile totals
                    if cm.get("bin_counts") is not None:
                        n_run = int(np.nansum(cm["bin_counts"]))
                        hits_total += int(round(cm["marginal_coverage"] * n_run))
                        n_total += n_run
                widths.append(cm["avg_width"])
            if n_total == 0:
                continue
            p = hits_total / n_total
            lo, hi = _wilson_ci(hits_total, n_total)
            widths = np.array(widths, float)
            nW = widths.size
            w_mean = float(np.mean(widths))
            w_std = float(np.std(widths, ddof=1)) if nW > 1 else 0.0
            w_lo, w_hi = _ci95_normal(np.array([w_mean]), np.array([w_std]), nW)
            marg_rows.append({
                "method": m,
                "coverage_mean": p,
                "coverage_ci95_low": lo,
                "coverage_ci95_high": hi,
                "width_mean": w_mean,
                "width_std": w_std,
                "width_ci95_low": float(w_lo[0]),
                "width_ci95_high": float(w_hi[0]),
                "n_runs": int(nW),
                "n_pooled": int(n_total),
            })
        df_cp_summary = pd.DataFrame(marg_rows)

        # Per‑decile conditional coverage (pooled Wilson CI) and width (mean ± CI across runs)
        dec_cov_rows = []
        dec_w_rows = []
        for m in methods_cp:
            # Accumulate hits/counts per decile over all runs (pooling)
            pooled_hits = None
            pooled_counts = None
            width_stack = []  # list of arrays (per run) for CI across runs
            for r in runs:
                cm = r["conformal"]["methods"].get(m)
                if cm is None or cm.get("bin_counts") is None:
                    continue
                hits = np.asarray(cm.get("bin_hits"), float) if cm.get("bin_hits") is not None else None
                cnts = np.asarray(cm.get("bin_counts"), float)
                if pooled_counts is None:
                    pooled_counts = np.zeros_like(cnts)
                    pooled_hits = np.zeros_like(cnts)
                pooled_counts += np.nan_to_num(cnts)
                if hits is not None:
                    pooled_hits += np.nan_to_num(hits)
                else:
                    # Fallback from bin_coverage * counts
                    cov = np.asarray(cm.get("bin_coverage"), float)
                    pooled_hits += np.nan_to_num(cov * cnts)
                # widths per decile for CI across runs
                if cm.get("bin_avg_width") is not None:
                    width_stack.append(np.asarray(cm["bin_avg_width"], float))
            if pooled_counts is None:
                continue
            D = pooled_counts.size
            for d in range(D):
                k = int(round(float(pooled_hits[d])))
                n = int(round(float(pooled_counts[d])))
                p = (k / n) if n > 0 else np.nan
                lo, hi = _wilson_ci(k, n)
                dec_cov_rows.append({
                    "method": m,
                    "decile": d + 1,
                    "coverage_mean": p,
                    "coverage_ci95_low": lo,
                    "coverage_ci95_high": hi,
                    "hits_total": k,
                    "n_total": n,
                })
            # width deciles: mean across runs with normal CI
            if width_stack:
                W = np.vstack(width_stack)
                mu = W.mean(axis=0)
                sd = W.std(axis=0, ddof=1) if W.shape[0] > 1 else np.zeros(W.shape[1])
                lo, hi = _ci95_normal(mu, sd, W.shape[0])
                for d in range(mu.size):
                    dec_w_rows.append({
                        "method": m,
                        "decile": d + 1,
                        "width_mean": float(mu[d]),
                        "width_ci95_low": float(lo[d]),
                        "width_ci95_high": float(hi[d]),
                        "n_runs": int(W.shape[0]),
                    })

        if dec_cov_rows:
            df_dec_cov = pd.DataFrame(dec_cov_rows)
            df_dec_cov.to_csv(os.path.join(rep_dir, "cp_deciles_coverage.csv"), index=False)
            # Plot coverage per‑decile mean ± CI
            plt.figure()
            for m in methods_cp:
                sub = df_dec_cov[df_dec_cov["method"] == m]
                if sub.empty:
                    continue
                x = sub["decile"].values
                # Uncomment to add CI
                # plt.fill_between(x, sub["coverage_ci95_low"], sub["coverage_ci95_high"], alpha=0.2)
                plt.plot(x, sub["coverage_mean"], marker="o", label=m)
            plt.xlabel("TDS decile"); plt.ylabel("Coverage")
            # Uncomment to show title
            # plt.title(f"{dataset} — CP conditional coverage ±95%CI (est={ne}, depth={md})")
            plt.legend(); plt.ylim(0, 1.05)
            plt.savefig(os.path.join(rep_dir, "cp_tds_deciles_ci.png"), bbox_inches="tight", dpi=180); plt.close()

        if dec_w_rows:
            df_dec_w = pd.DataFrame(dec_w_rows)
            df_dec_w.to_csv(os.path.join(rep_dir, "cp_deciles_width.csv"), index=False)
            # Plot width per‑decile mean ± CI
            plt.figure()
            for m in methods_cp:
                sub = df_dec_w[df_dec_w["method"] == m]
                if sub.empty:
                    continue
                x = sub["decile"].values
                plt.fill_between(x, sub["width_ci95_low"], sub["width_ci95_high"], alpha=0.2)
                plt.plot(x, sub["decile"], sub["width_mean"], marker="o", label=m)
            plt.xlabel("TDS decile"); plt.ylabel("Interval width")
            plt.title(f"{dataset} — CP interval width ±95%CI (est={ne}, depth={md})")
            plt.legend(); plt.savefig(os.path.join(rep_dir, "cp_tds_width_deciles_ci.png"), bbox_inches="tight", dpi=180); plt.close()

        # -------- Compute MACE and coverage trend slope and add to cp_summary.csv --------
        # MACE: mean absolute coverage error across deciles (equal weight) vs TARGET_COV
        # Trend slope: OLS slope of coverage_mean ~ decile (1..10)
        mace_map = {}
        maxce_map = {}
        slope_map = {}
        for m in methods_cp:
            sub = df_dec_cov[df_dec_cov["method"] == m]
            if sub.empty:
                mace_map[m] = np.nan
                slope_map[m] = np.nan
                continue
            y = sub.sort_values("decile")["coverage_mean"].to_numpy(dtype=float)
            x = sub.sort_values("decile")["decile"].to_numpy(dtype=float)
            mask = np.isfinite(y)
            if not np.any(mask):
                mace_map[m] = np.nan
                maxce_map[m] = np.nan
                slope_map[m] = np.nan
            else:
                yv = y[mask]
                xv = x[mask]
                mace_map[m] = float(np.mean(np.maximum(TARGET_COV - yv, 0)))
                maxce_map[m] = float(np.max(np.maximum(TARGET_COV - yv, 0)))
                # OLS slope (no intercept adjustment needed beyond standard formula)
                xbar = xv.mean(); ybar = yv.mean()
                denom = np.sum((xv - xbar)**2)
                slope_map[m] = float(np.sum((xv - xbar)*(yv - ybar)) / denom) if denom > 0 else np.nan

        if not df_cp_summary.empty:
            df_cp_summary["mace_deciles"] = df_cp_summary["method"].map(mace_map)
            df_cp_summary["maxce_deciles"] = df_cp_summary["method"].map(maxce_map)
            df_cp_summary["cov_trend_slope"] = df_cp_summary["method"].map(slope_map)
            df_cp_summary.to_csv(os.path.join(rep_dir, "cp_summary.csv"), index=False)
        else:
            # still write an empty shell with headers
            pd.DataFrame(columns=["method","coverage_mean","coverage_ci95_low","coverage_ci95_high","width_mean","width_std","width_ci95_low","width_ci95_high","n_runs","n_pooled","mace_deciles","maxce_deciles","cov_trend_slope"]).to_csv(os.path.join(rep_dir, "cp_summary.csv"), index=False)

        # ======================
        # Difficulty summary
        # ======================
        # Collate pearson/spearman across runs for each difficulty method
        diff_methods = sorted({k for r in runs for k in (r.get("difficulty") or {}).keys()})
        diff_rows = []
        for m in diff_methods:
            pear = []
            spear = []
            for r in runs:
                d = r.get("difficulty", {})
                dm = d.get(m)
                if not dm:
                    continue
                if dm.get("pearson") is not None:
                    pear.append(float(dm["pearson"]))
                if dm.get("spearman") is not None:
                    spear.append(float(dm["spearman"]))
            # pearson summary
            if len(pear) > 0:
                arr = np.asarray(pear, float)
                mu = float(np.mean(arr))
                sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
                lo, hi = _ci95_normal(np.array([mu]), np.array([sd]), arr.size)
                diff_rows.append({
                    "method": m,
                    "metric": "pearson",
                    "mean": mu,
                    "std": sd,
                    "n": int(arr.size),
                    "ci95_low": float(lo[0]),
                    "ci95_high": float(hi[0]),
                })
            # spearman summary
            if len(spear) > 0:
                arr = np.asarray(spear, float)
                mu = float(np.mean(arr))
                sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
                lo, hi = _ci95_normal(np.array([mu]), np.array([sd]), arr.size)
                diff_rows.append({
                    "method": m,
                    "metric": "spearman",
                    "mean": mu,
                    "std": sd,
                    "n": int(arr.size),
                    "ci95_low": float(lo[0]),
                    "ci95_high": float(hi[0]),
                })
        if diff_rows:
            df_diff = pd.DataFrame(diff_rows)
            df_diff.to_csv(os.path.join(rep_dir, "difficulty_summary.csv"), index=False)

        # Manifest
        manifest = {
            "dataset": dataset,
            "n_estimators": ne,
            "max_depth": md,
            "n_runs": len(runs),
            "files": {
                "selection_summary": "selection_summary.csv",
                "rc_curves_mean_ci": "rc_curves_mean_ci.csv",
                "cp_summary": "cp_summary.csv",
                "cp_deciles_coverage": "cp_deciles_coverage.csv" if dec_cov_rows else None,
                "cp_deciles_width": "cp_deciles_width.csv" if dec_w_rows else None,
                "rc_plot": "rc_curves_mean_ci.png" if curve_rows else None,
                "cp_cov_plot": "cp_tds_deciles_ci.png" if dec_cov_rows else None,
                "cp_width_plot": "cp_tds_width_deciles_ci.png" if dec_w_rows else None,
                "difficulty_summary": "difficulty_summary.csv" if diff_rows else None,
            }
        }
        with open(os.path.join(rep_dir, "report_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)


def aggregate_all_reports(roots):
    filenames = ['cp_summary.csv', 'difficulty_summary.csv', 'selection_summary.csv']

    for root in roots:
        df_cp = pd.DataFrame()
        df_diff = pd.DataFrame()
        df_sel = pd.DataFrame()
        reports = dict(zip(filenames, [df_cp, df_diff, df_sel]))
        for dirpath, _, _ in os.walk(root):
            if dirpath.endswith("report"):
                for filename in filenames:
                    # Load results table
                    dfr = pd.read_csv(Path(dirpath) / filename)

                    # Add records with metadata
                    parent_folder = str(Path(dirpath))
                    parts = dirpath.split('/')
                    est_depth_parts = parts[-2].split("_depth")
                    n_estimators = int(est_depth_parts[0][len('est'):])
                    depth = int(est_depth_parts[1])
                    dataset = parts[-3]
                    logger.info(f"Aggregating {filename} in {parent_folder}...")
                    for _, row in dfr.iterrows():
                        new_row = {
                            'parent_folder': parent_folder,
                            'dataset': dataset,
                            'n_estimators': n_estimators,
                            'depth': depth,
                        }
                        new_row.update(row)
                        reports[filename] = pd.concat([reports[filename], pd.DataFrame([new_row])], ignore_index=True)

        # Save updated results
        for filename in filenames:
            df_all = reports[filename]
            all_results_file = 'all_' + filename
            df_all.to_csv(Path(root) / all_results_file, index=False)


if __name__ == "__main__":
    logger = setup_logging(name='utils_experiments')

    run_experiments()

    # roots = ["Results/Regression/Utils/"]
    # aggregate_all_reports(roots)

    print('Done :]')
