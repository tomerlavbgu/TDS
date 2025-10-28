import os
import glob
import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime

# =====================================================
# CLASSIFICATION ADD-ONS
# - Selective classification AURC (0–1 loss): TDS vs max-softmax, margin, entropy
# - TDS-Mondrian classification conformal prediction (per-bin thresholds on 1 - p_y)
# - per-method timing recorded into metrics.json
# =====================================================

import numpy as np
from typing import Dict, Tuple, Optional, List, Sequence, Any

import pandas as pd

from difficulty_classification import SampleDifficultyMeasures
from difficulty_regression import calc_difficulty_metrics
from utils import gen_all_for_dataset, setup_logging


# =====================================================
# Helpers
# =====================================================

def _check_proba(proba: np.ndarray) -> np.ndarray:
    P = np.asarray(proba, dtype=float)
    if P.ndim != 2:
        raise ValueError("proba must be (n_samples, n_classes)")
    s = P.sum(axis=1, keepdims=True) + 1e-12
    return P / s


def _interp_curve(cov: Sequence[float], risk: Sequence[float], grid: np.ndarray) -> np.ndarray:
    cov = np.asarray(cov, float)
    risk = np.asarray(risk, float)
    eps = 1e-12
    cov = np.clip(cov, 0.0, 1.0)
    if cov.ndim != 1 or risk.ndim != 1 or cov.size != risk.size:
        raise ValueError("coverage and risk must be 1D of equal length")
    if cov.size == 0:
        return np.full_like(grid, np.nan, dtype=float)
    # monotone non-decreasing coverage for stable interpolation
    cov = np.maximum.accumulate(cov + eps) - eps
    return np.interp(grid, cov, risk, left=risk[0], right=risk[-1])


def _aurc(coverage: np.ndarray, risk: np.ndarray) -> float:
    c = np.asarray(coverage, float); r = np.asarray(risk, float)
    order = np.argsort(c)
    return float(np.trapz(r[order], c[order]))


def _normalized_aurc_from_err(cov: np.ndarray, risk: np.ndarray, err: np.ndarray) -> Dict[str, float]:
    """Compute AURC + normalized AURC using accept-all baseline from 0–1 error."""
    auc = _aurc(cov, risk)
    r_full = float(np.mean(np.asarray(err, float)))  # overall error at full coverage
    saved = r_full - auc
    naurc = saved / r_full if r_full > 0 else np.nan
    return {"aurc": auc, "r_full": r_full, "saved": float(saved), "normalized": float(naurc)}


# =====================================================
# Selective Classification (Risk–Coverage on 0–1 loss)
# =====================================================

def classification_selective_curves(
    y_true: np.ndarray,
    proba: np.ndarray,
    tds: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Return RC curves for multiple orderings. Risk is 0–1 error rate."""
    y_true = np.asarray(y_true, int)
    P = _check_proba(proba)
    tds = np.asarray(tds, float)
    n = P.shape[0]
    if y_true.shape[0] != n or tds.shape[0] != n:
        raise ValueError("Mismatched lengths among y_true/proba/tds.")

    y_pred = np.argmax(P, axis=1)
    err = (y_pred != y_true).astype(float)

    def rc_from_order(order_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        e_sorted = err[order_idx]
        cum_e = np.cumsum(e_sorted)
        idx = np.arange(1, n + 1, dtype=float)
        cov = idx / n
        risk = cum_e / idx
        return cov, risk, float(np.trapz(risk, cov))

    order_tds = np.argsort(tds)  # easy first
    cov_tds, risk_tds, aurc_tds = rc_from_order(order_tds)

    maxp = np.max(P, axis=1)
    order_conf = np.argsort(-maxp)
    cov_conf, risk_conf, aurc_conf = rc_from_order(order_conf)

    srt = np.sort(P, axis=1)
    margins = srt[:, -1] - srt[:, -2]
    order_margin = np.argsort(-margins)
    cov_margin, risk_margin, aurc_margin = rc_from_order(order_margin)

    ent = -(P * (np.log(P + 1e-12))).sum(axis=1)
    order_ent = np.argsort(ent)  # low entropy first
    cov_ent, risk_ent, aurc_ent = rc_from_order(order_ent)

    return {
        "TDS": (cov_tds, risk_tds, aurc_tds),
        "MaxSoftmax": (cov_conf, risk_conf, aurc_conf),
        "Margin": (cov_margin, risk_margin, aurc_margin),
        "Entropy": (cov_ent, risk_ent, aurc_ent),
    }


# =====================================================
# Classification Conformal Prediction (Prediction Sets)
# =====================================================

def cls_conformal_calibrate_vanilla(
    y_cal: np.ndarray,
    proba_cal: np.ndarray,
    alpha: float = 0.1,
) -> float:
    y_cal = np.asarray(y_cal, int)
    P = _check_proba(proba_cal)
    s = 1.0 - P[np.arange(P.shape[0]), y_cal]
    n = s.size
    q_level = np.ceil((n + 1) * (1.0 - alpha)) / n
    q_level = float(np.clip(q_level, 0.0, 1.0))
    return float(np.quantile(np.sort(s), q_level, method="higher"))

def cls_conformal_predict_sets(
    proba_test: np.ndarray,
    qhat: float,
) -> Tuple[np.ndarray, np.ndarray]:
    P = _check_proba(proba_test)
    thresh = 1.0 - qhat
    setsz = (P >= thresh).sum(axis=1)
    return np.full(P.shape[0], thresh, dtype=float), setsz

def cls_tds_mondrian_calibrate(
    y_cal: np.ndarray,
    proba_cal: np.ndarray,
    tds_cal: np.ndarray,
    alpha: float = 0.1,
    K: int = 10,
    min_bin: int = 20,
) -> Dict[str, np.ndarray]:
    y_cal = np.asarray(y_cal, int)
    P = _check_proba(proba_cal)
    tds_cal = np.asarray(tds_cal, float)

    s = 1.0 - P[np.arange(P.shape[0]), y_cal]

    n = s.size
    q_level = np.ceil((n + 1) * (1.0 - alpha)) / n
    q_global = float(np.quantile(np.sort(s), float(np.clip(q_level, 0.0, 1.0)), method="higher"))

    edges = np.quantile(tds_cal, np.linspace(0.0, 1.0, K + 1))
    q_bins = np.full(K, np.nan, float)
    counts = np.zeros(K, int)

    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        mask = (tds_cal >= lo) & (tds_cal < hi if k < K - 1 else tds_cal <= hi)
        sk = s[mask]
        counts[k] = sk.size
        if sk.size >= min_bin:
            n_k = sk.size
            q_level_k = np.ceil((n_k + 1) * (1.0 - alpha)) / n_k
            q_bins[k] = float(np.quantile(np.sort(sk), float(np.clip(q_level_k, 0.0, 1.0)), method="higher"))
        else:
            q_bins[k] = q_global

    return {"bin_edges": edges, "q_bins": q_bins, "counts": counts, "q_global": q_global}

def cls_tds_mondrian_predict_sets(
    proba_test: np.ndarray,
    tds_test: np.ndarray,
    calib: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    P = _check_proba(proba_test)
    tds_test = np.asarray(tds_test, float)
    edges = calib["bin_edges"]
    q_bins = calib["q_bins"]
    K = q_bins.shape[0]

    idx = np.searchsorted(edges[1:-1], tds_test, side="right")
    idx = np.clip(idx, 0, K - 1)
    thresh = 1.0 - q_bins[idx]
    setsz = (P >= thresh[:, None]).sum(axis=1)
    return thresh, setsz


def cls_feature_mondrian_calibrate(
    y_cal: np.ndarray,
    proba_cal: np.ndarray,
    alpha: float = 0.1,
    K: int = 10,
    min_bin: int = 20,
) -> Dict[str, np.ndarray]:
    """Mondrian bins by max-softmax on calibration set."""
    y_cal = np.asarray(y_cal, int)
    P = _check_proba(proba_cal)
    s = 1.0 - P[np.arange(P.shape[0]), y_cal]
    pmax = np.max(P, axis=1)

    n = s.size
    q_level = np.ceil((n + 1) * (1.0 - alpha)) / n
    q_global = float(np.quantile(np.sort(s), float(np.clip(q_level, 0.0, 1.0)), method="higher"))

    edges = np.quantile(pmax, np.linspace(0.0, 1.0, K + 1))
    q_bins = np.full(K, np.nan, float)
    counts = np.zeros(K, int)

    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        mask = (pmax >= lo) & (pmax < hi if k < K - 1 else pmax <= hi)
        sk = s[mask]
        counts[k] = sk.size
        if sk.size >= min_bin:
            n_k = sk.size
            q_level_k = np.ceil((n_k + 1) * (1.0 - alpha)) / n_k
            q_bins[k] = float(np.quantile(np.sort(sk), float(np.clip(q_level_k, 0.0, 1.0)), method="higher"))
        else:
            q_bins[k] = q_global

    return {"bin_edges": edges, "q_bins": q_bins, "counts": counts, "q_global": q_global}


def cls_feature_mondrian_predict_sets(
    proba_test: np.ndarray,
    calib: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    P = _check_proba(proba_test)
    pmax = np.max(P, axis=1)
    edges = calib["bin_edges"]
    q_bins = calib["q_bins"]
    K = q_bins.shape[0]

    idx = np.searchsorted(edges[1:-1], pmax, side="right")
    idx = np.clip(idx, 0, K - 1)
    thresh = 1.0 - q_bins[idx]
    setsz = (P >= thresh[:, None]).sum(axis=1)
    return thresh, setsz


def classification_cp_metrics(
    y_true: np.ndarray,
    proba_test: np.ndarray,
    thresholds: np.ndarray,
    tds_test: Optional[np.ndarray] = None,
    n_bins: int = 10,
) -> Dict[str, object]:
    y_true = np.asarray(y_true, int)
    P = _check_proba(proba_test)
    thr = np.asarray(thresholds, float)
    n = P.shape[0]

    covered = P[np.arange(n), y_true] >= thr
    setsz = (P >= thr[:, None]).sum(axis=1)

    out = {
        "marginal_coverage": float(np.mean(covered)),
        "avg_set_size": float(np.mean(setsz)),
        "bin_edges": None,
        "bin_coverage": None,
        "bin_counts": None,
        "bin_hits": None,
        "bin_avg_set_size": None,
    }

    if tds_test is not None:
        t = np.asarray(tds_test, float)
        edges = np.quantile(t, np.linspace(0.0, 1.0, n_bins + 1))
        cov_bins = np.zeros(n_bins, float)
        cnt_bins = np.zeros(n_bins, int)
        hit_bins = np.zeros(n_bins, int)
        w_bins = np.zeros(n_bins, float)
        for k in range(n_bins):
            lo, hi = edges[k], edges[k + 1]
            m = (t >= lo) & (t < hi if k < n_bins - 1 else t <= hi)
            cnt = int(np.sum(m))
            cnt_bins[k] = cnt
            if cnt > 0:
                cov_bins[k] = float(np.mean(covered[m]))
                hit_bins[k] = int(np.sum(covered[m]))
                w_bins[k] = float(np.mean(setsz[m]))
            else:
                cov_bins[k] = np.nan
                hit_bins[k] = 0
                w_bins[k] = np.nan
        out.update({
            "bin_edges": edges,
            "bin_coverage": cov_bins,
            "bin_counts": cnt_bins,
            "bin_hits": hit_bins,
            "bin_avg_set_size": w_bins,
        })

    return out


# =====================================================
# Per‑run JSON writer (like regression version)
# =====================================================

@dataclass
class RunMeta:
    dataset: str
    seed: int
    n_estimators: int
    max_depth: int
    alpha: float
    timestamp: str


def _to_list(a: Optional[np.ndarray]) -> Optional[List[float]]:
    if a is None:
        return None
    return np.asarray(a).tolist()


def run_all_for_dataset_classification(
    X_train: Optional[np.ndarray],
    y_train: np.ndarray,
    X_cal: Optional[np.ndarray],
    y_cal: np.ndarray,
    X_test: Optional[np.ndarray],
    y_test: np.ndarray,
    proba_train: Optional[np.ndarray],
    proba_cal: Optional[np.ndarray],
    proba_test: Optional[np.ndarray],
    tds_train: np.ndarray,
    tds_cal: np.ndarray,
    tds_test: np.ndarray,
    *,
    meta: RunMeta,
    outdir: str,
    random_state: int = 0,
) -> str:
    os.makedirs(outdir, exist_ok=True)

    t_run0 = time.perf_counter()
    timing: Dict[str, Any] = {"model_fit_sec": 0.0, "difficulty_sec": 0.0, "selection": {}, "conformal": {}}

    need_model = (proba_train is None or proba_cal is None or proba_test is None)
    if need_model:
        raise ValueError("Need to provide probas to compute selection.")

    # Difficulty scores (timed)
    t0 = time.perf_counter()
    true_probs = proba_test[np.arange(len(y_test)), y_test]
    err     = -np.log(true_probs + 1e-15)
    kdn_scores = SampleDifficultyMeasures.k_disagreeing_neighbors(X_test, y_test, k=5)
    dih_scores = SampleDifficultyMeasures.dynamic_instance_hardness(X_test, y_test)
    co_scores = SampleDifficultyMeasures.class_overlap(X_test, y_test)
    traj_scores = tds_test

    scores = {'trajectory': traj_scores, 'kdn':  kdn_scores, 'dih': dih_scores, 'class overlap': co_scores}
    diff_scores = pd.DataFrame(scores, index=np.arange(len(X_test)))
    diff = calc_difficulty_metrics('NA', diff_scores, err)
    diff.drop('dataset', axis=1, inplace=True)
    diff = diff.set_index("method")[["pearson", "spearman"]].to_dict(orient="index")
    timing["difficulty_sec"] = time.perf_counter() - t0

    # --- Selection (0–1 error) ---
    Ptest = _check_proba(proba_test)
    y_pred = np.argmax(Ptest, axis=1)
    err_vec = (y_pred != y_test).astype(float)

    selection: Dict[str, Any] = {"r_full_err": float(np.mean(err_vec)), "methods": {}, "downsampled": {}}

    # Downsample grid (10 points: 0.1..1.0)
    grid10 = np.linspace(0.1, 1.0, 10)

    # Orders and per‑method timings
    n = Ptest.shape[0]
    idx_arr = np.arange(1, n + 1, dtype=float)
    def rc_from_order(order_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        e_sorted = err_vec[order_idx]
        cum_e = np.cumsum(e_sorted)
        cov = idx_arr / n
        risk = cum_e / idx_arr
        return cov, risk

    # TDS
    t0 = time.perf_counter()
    order_tds = np.argsort(tds_test)
    cov_tds, risk_tds = rc_from_order(order_tds)
    stats_tds = _normalized_aurc_from_err(cov_tds, risk_tds, err_vec)
    dt = time.perf_counter() - t0
    selection["methods"]["TDS"] = {**stats_tds, "time_sec": dt}
    selection["downsampled"]["TDS"] = {"coverage": grid10.tolist(), "risk": _interp_curve(cov_tds, risk_tds, grid10).tolist()}
    timing["selection"]["TDS"] = dt

    # MaxSoftmax (confidence)
    t0 = time.perf_counter()
    maxp = np.max(Ptest, axis=1)
    order_conf = np.argsort(-maxp)
    cov_conf, risk_conf = rc_from_order(order_conf)
    stats_conf = _normalized_aurc_from_err(cov_conf, risk_conf, err_vec)
    dt = time.perf_counter() - t0
    selection["methods"]["MaxSoftmax"] = {**stats_conf, "time_sec": dt}
    selection["downsampled"]["MaxSoftmax"] = {"coverage": grid10.tolist(), "risk": _interp_curve(cov_conf, risk_conf, grid10).tolist()}
    timing["selection"]["MaxSoftmax"] = dt

    # Margin
    t0 = time.perf_counter()
    srt = np.sort(Ptest, axis=1)
    margins = srt[:, -1] - srt[:, -2]
    order_margin = np.argsort(-margins)
    cov_margin, risk_margin = rc_from_order(order_margin)
    stats_margin = _normalized_aurc_from_err(cov_margin, risk_margin, err_vec)
    dt = time.perf_counter() - t0
    selection["methods"]["Margin"] = {**stats_margin, "time_sec": dt}
    selection["downsampled"]["Margin"] = {"coverage": grid10.tolist(), "risk": _interp_curve(cov_margin, risk_margin, grid10).tolist()}
    timing["selection"]["Margin"] = dt

    # Entropy
    t0 = time.perf_counter()
    ent = -(Ptest * (np.log(Ptest + 1e-12))).sum(axis=1)
    order_ent = np.argsort(ent)
    cov_ent, risk_ent = rc_from_order(order_ent)
    stats_ent = _normalized_aurc_from_err(cov_ent, risk_ent, err_vec)
    dt = time.perf_counter() - t0
    selection["methods"]["Entropy"] = {**stats_ent, "time_sec": dt}
    selection["downsampled"]["Entropy"] = {"coverage": grid10.tolist(), "risk": _interp_curve(cov_ent, risk_ent, grid10).tolist()}
    timing["selection"]["Entropy"] = dt

    # --- Conformal prediction (prediction sets) ---
    conformal: Dict[str, Any] = {"alpha": meta.alpha, "n_cal": int(y_cal.shape[0]), "methods": {}}

    # Vanilla
    t0 = time.perf_counter()
    qhat = cls_conformal_calibrate_vanilla(y_cal, proba_cal, alpha=meta.alpha)
    thr_v, _ = cls_conformal_predict_sets(proba_test, qhat)
    met_v = classification_cp_metrics(y_test, proba_test, thr_v, tds_test=tds_test, n_bins=10)
    dt = time.perf_counter() - t0
    conformal["methods"]["vanilla"] = {
        "marginal_coverage": met_v["marginal_coverage"],
        "avg_set_size": met_v["avg_set_size"],
        "bin_edges": _to_list(met_v["bin_edges"]),
        "bin_coverage": _to_list(met_v["bin_coverage"]),
        "bin_counts": _to_list(met_v["bin_counts"]),
        "bin_hits": _to_list(met_v["bin_hits"]),
        "bin_avg_set_size": _to_list(met_v["bin_avg_set_size"]),
        "time_sec": dt,
    }
    timing["conformal"]["vanilla"] = dt

    # TDS‑Mondrian
    t0 = time.perf_counter()
    calib_tds = cls_tds_mondrian_calibrate(y_cal, proba_cal, tds_cal, alpha=meta.alpha, K=10, min_bin=20)
    thr_m, _ = cls_tds_mondrian_predict_sets(proba_test, tds_test, calib_tds)
    met_m = classification_cp_metrics(y_test, proba_test, thr_m, tds_test=tds_test, n_bins=10)
    dt = time.perf_counter() - t0
    conformal["methods"]["tds_mondrian"] = {
        "marginal_coverage": met_m["marginal_coverage"],
        "avg_set_size": met_m["avg_set_size"],
        "bin_edges": _to_list(met_m["bin_edges"]),
        "bin_coverage": _to_list(met_m["bin_coverage"]),
        "bin_counts": _to_list(met_m["bin_counts"]),
        "bin_hits": _to_list(met_m["bin_hits"]),
        "bin_avg_set_size": _to_list(met_m["bin_avg_set_size"]),
        "time_sec": dt,
    }
    timing["conformal"]["tds_mondrian"] = dt

    # Feature‑Mondrian (by p_max)
    t0 = time.perf_counter()
    calib_feat = cls_feature_mondrian_calibrate(y_cal, proba_cal, alpha=meta.alpha, K=10, min_bin=20)
    thr_f, _ = cls_feature_mondrian_predict_sets(proba_test, calib_feat)
    met_f = classification_cp_metrics(y_test, proba_test, thr_f, tds_test=tds_test, n_bins=10)
    dt = time.perf_counter() - t0
    conformal["methods"]["feature_mondrian"] = {
        "marginal_coverage": met_f["marginal_coverage"],
        "avg_set_size": met_f["avg_set_size"],
        "bin_edges": _to_list(met_f["bin_edges"]),
        "bin_coverage": _to_list(met_f["bin_coverage"]),
        "bin_counts": _to_list(met_f["bin_counts"]),
        "bin_hits": _to_list(met_f["bin_hits"]),
        "bin_avg_set_size": _to_list(met_f["bin_avg_set_size"]),
        "time_sec": dt,
    }
    timing["conformal"]["feature_mondrian"] = dt

    record = {"meta": asdict(meta), "selection": selection, "conformal": conformal, "difficulty": diff, "timing": {**timing, "total_run_sec": time.perf_counter() - t_run0}}

    json_path = os.path.join(outdir, "metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return json_path


# =====================================================
# Experiment runner (grid over datasets/trees/depth/seeds)
# =====================================================

def run_experiments(config_override=None):
    logger = setup_logging(name="cls_experiments")
    base = json.load(open("config_example_classification.json"))
    # Override config by config_override
    if config_override is not None:
        base.update(config_override)

    datasets = base.get("datasets") or [base.get("dataset", "adult")]
    n_estimators_list = base.get("n_estimators", [100, 300, 1000])
    max_depths = base.get("max_depths", [6])

    repeats = base.get("repeats", 5)
    rng = np.random.RandomState(base.get("random_state", 42))
    seeds = rng.randint(0, 2**31 - 1, size=repeats).tolist()

    base_outdir = base.get("results_dir", "./Results/Classification/Utils")

    for ds in datasets:
        for ne in n_estimators_list:
            for md in max_depths:
                for i, seed in enumerate(seeds):
                    logger.info(f"[CLS] {ds} — est={ne}, depth={md}, seed={seed} ({i+1}/{repeats})")
                    cfg = dict(base)
                    cfg.update({"dataset": ds, "random_state": seed, "n_estimators": ne, "max_depth": md})

                    # Obtain arrays (implementation depends on your utils)
                    data = gen_all_for_dataset(ds, task="classification", config=cfg)

                    def get(name):
                        try:
                            return data[name]
                        except Exception:
                            return None

                    X_train = get("X_train"); y_train = get("y_train")
                    X_cal   = get("X_cal");   y_cal   = get("y_cal")
                    X_test  = get("X_test");  y_test  = get("y_test")
                    proba_train = get("proba_train"); proba_cal = get("proba_cal"); proba_test = get("proba_test")
                    tds_train = get("tds_train"); tds_cal = get("tds_cal"); tds_test = get("tds_test")

                    if any(v is None for v in [y_train, y_cal, y_test, tds_train, tds_cal, tds_test]):
                        raise SystemExit("Dataset must provide y_* and tds_* (and X_* if proba_* not given).")

                    run_outdir = os.path.join(base_outdir, ds, f"est{ne}_depth{md}", f"seed_{seed}")
                    meta = RunMeta(dataset=ds, seed=seed, n_estimators=ne, max_depth=md, alpha=base.get("alpha", 0.1), timestamp=datetime.now().isoformat(timespec="seconds"))

                    _ = run_all_for_dataset_classification(
                        X_train, y_train,
                        X_cal,   y_cal,
                        X_test,  y_test,
                        proba_train, proba_cal, proba_test,
                        tds_train, tds_cal, tds_test,
                        meta=meta,
                        outdir=run_outdir,
                        random_state=seed,
                    )


# =====================================================
# Report generator (mean ± 95% CI; no best marking)
# =====================================================

def _ci95_normal(mean: np.ndarray, std: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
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


def generate_dataset_report_by_params(base_outdir: str, dataset: str, *, coverage_points: int = 200) -> None:
    """
    For every (n_estimators, max_depth) under `<base_outdir>/<dataset>`:
      • Read all `metrics.json` for that config (all seeds)
      • Build CSVs and plots for Selection (RC/AURC) and Conformal Prediction
      • Plots show MEAN lines with 95% CI ribbons; CSVs include CI columns
    """
    import matplotlib.pyplot as plt

    groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    TARGET_COV = 0.9  # for MACE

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
                    "r_full_err": r["selection"].get("r_full_err", sm.get("r_full", np.nan)),
                })
                ds = r["selection"].get("downsampled", {}).get(m)
                if ds is not None:
                    cov, risk = ds["coverage"], ds["risk"]
                    curves_store[m].append(_interp_curve(cov, risk, grid))

        df_sel = pd.DataFrame(rows_sel)
        sel_summary_rows = []
        for m in methods_sel:
            sub = df_sel[df_sel["method"] == m]
            if len(sub) == 0:
                continue
            n = len(sub)
            for col in ["aurc", "naurc", "saved", "r_full_err"]:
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

        # Curves mean ± 95% CI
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

            plt.figure()
            for m in methods_sel:
                sub = df_curves[df_curves["method"] == m]
                if sub.empty:
                    continue
                plt.fill_between(sub["coverage"], sub["risk_ci95_low"], sub["risk_ci95_high"], alpha=0.2)
                plt.plot(sub["coverage"], sub["risk_mean"], label=m)
            plt.xlabel("Coverage"); plt.ylabel("Error rate")
            plt.title(f"{dataset} — RC mean±95%CI (est={ne}, depth={md})")
            plt.legend(); plt.savefig(os.path.join(rep_dir, "rc_curves_mean_ci.png"), bbox_inches="tight", dpi=180); plt.close()

        # ======================
        # Conformal aggregation
        # ======================
        methods_cp = sorted({m for r in runs for m in r["conformal"]["methods"].keys()})

        # Marginal coverage & set size
        marg_rows = []
        for m in methods_cp:
            hits_total = 0
            n_total = 0
            set_sizes = []
            for r in runs:
                cm = r["conformal"]["methods"].get(m)
                if cm is None:
                    continue
                if cm.get("bin_hits") is not None and cm.get("bin_counts") is not None:
                    hits_total += int(np.nansum(cm["bin_hits"]))
                    n_total += int(np.nansum(cm["bin_counts"]))
                else:
                    if cm.get("bin_counts") is not None:
                        n_run = int(np.nansum(cm["bin_counts"]))
                        hits_total += int(round(cm["marginal_coverage"] * n_run))
                        n_total += n_run
                set_sizes.append(cm.get("avg_set_size", np.nan))
            if n_total == 0:
                continue
            p = hits_total / n_total
            lo, hi = _wilson_ci(hits_total, n_total)
            set_sizes = np.array(set_sizes, float)
            nW = int(np.sum(np.isfinite(set_sizes)))
            w_mean = float(np.nanmean(set_sizes))
            w_std = float(np.nanstd(set_sizes, ddof=1)) if nW > 1 else 0.0
            w_lo, w_hi = _ci95_normal(np.array([w_mean]), np.array([w_std]), max(nW, 1))
            marg_rows.append({
                "method": m,
                "coverage_mean": p,
                "coverage_ci95_low": lo,
                "coverage_ci95_high": hi,
                "set_size_mean": w_mean,
                "set_size_std": w_std,
                "set_size_ci95_low": float(w_lo[0]),
                "set_size_ci95_high": float(w_hi[0]),
                "n_runs": int(len(runs)),
                "n_pooled": int(n_total),
            })
        df_cp_summary = pd.DataFrame(marg_rows)

        # Per‑decile conditional coverage (pooled Wilson CI) and set size (mean ± CI across runs)
        dec_cov_rows = []
        dec_w_rows = []
        for m in methods_cp:
            pooled_hits = None
            pooled_counts = None
            width_stack = []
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
                    cov = np.asarray(cm.get("bin_coverage"), float)
                    pooled_hits += np.nan_to_num(cov * cnts)
                if cm.get("bin_avg_set_size") is not None:
                    width_stack.append(np.asarray(cm["bin_avg_set_size"], float))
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
            if width_stack:
                W = np.vstack(width_stack)
                mu = W.mean(axis=0)
                sd = W.std(axis=0, ddof=1) if W.shape[0] > 1 else np.zeros(W.shape[1])
                lo, hi = _ci95_normal(mu, sd, W.shape[0])
                for d in range(mu.size):
                    dec_w_rows.append({
                        "method": m,
                        "decile": d + 1,
                        "set_size_mean": float(mu[d]),
                        "set_size_ci95_low": float(lo[d]),
                        "set_size_ci95_high": float(hi[d]),
                        "n_runs": int(W.shape[0]),
                    })

        if dec_cov_rows:
            df_dec_cov = pd.DataFrame(dec_cov_rows)
            df_dec_cov.to_csv(os.path.join(rep_dir, "cp_deciles_coverage.csv"), index=False)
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
            # Uncomment to display title
            # plt.title(f"{dataset} — CP conditional coverage ±95%CI (est={ne}, depth={md})")
            plt.legend(); plt.ylim(0, 1.05)
            plt.savefig(os.path.join(rep_dir, "cp_tds_deciles_ci.png"), bbox_inches="tight", dpi=180); plt.close()

        if dec_w_rows:
            df_dec_w = pd.DataFrame(dec_w_rows)
            df_dec_w.to_csv(os.path.join(rep_dir, "cp_deciles_set_size.csv"), index=False)
            plt.figure()
            for m in methods_cp:
                sub = df_dec_w[df_dec_w["method"] == m]
                if sub.empty:
                    continue
                x = sub["decile"].values
                plt.fill_between(x, sub["set_size_ci95_low"], sub["set_size_ci95_high"], alpha=0.2)
                plt.plot(x, sub["set_size_mean"], marker="o", label=m)
            plt.xlabel("TDS decile"); plt.ylabel("Prediction set size")
            plt.title(f"{dataset} — CP set size ±95%CI (est={ne}, depth={md})")
            plt.legend(); plt.savefig(os.path.join(rep_dir, "cp_tds_set_size_deciles_ci.png"), bbox_inches="tight", dpi=180); plt.close()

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
                "cp_deciles_set_size": "cp_deciles_set_size.csv" if dec_w_rows else None,
                "rc_plot": "rc_curves_mean_ci.png",
                "cp_cov_plot": "cp_tds_deciles_ci.png" if dec_cov_rows else None,
                "cp_setsize_plot": "cp_tds_set_size_deciles_ci.png" if dec_w_rows else None,
                "difficulty_summary": "difficulty_summary.csv" if diff_rows else None,
            }
        }
        with open(os.path.join(rep_dir, "report_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)


# =====================================================
# Entrypoint
# =====================================================
if __name__ == "__main__":

    logger = setup_logging(name='utils_experiments')
    run_experiments()

    print("Done :]")
