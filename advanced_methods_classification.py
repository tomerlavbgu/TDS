
"""
Advanced Active Learning Methods for XGBoost

All selectors implement:
    select(model, labeled_X, labeled_y, pool_X, n_samples) -> np.ndarray (pool indices)
"""

from __future__ import annotations

import numpy as np
from typing import Optional
from abc import ABC, abstractmethod

from scipy.spatial.distance import cdist
from scipy.stats import entropy
from sklearn.cluster import kmeans_plusplus
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils import check_random_state

import xgboost as xgb


# ------------------------------- Base ---------------------------------

class BaseSelector(ABC):
    """Base class for all active learning selectors."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng_ = check_random_state(random_state)

    @abstractmethod
    def select(
        self,
        model: xgb.XGBClassifier,
        calibrate,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        """Return indices (relative to pool_X) of the selected samples."""
        raise NotImplementedError


# ------------------------ Uncertainty Sampling -------------------------

class UncertaintySampling(BaseSelector):
    """
    Uncertainty sampling with multiple strategies:
    - 'least_confident' (1 - max p)
    - 'margin' (1 - (p_max - p_second))
    - 'entropy' (Shannon entropy of p)
    """

    def __init__(self, strategy: str = "least_confident", random_state: int = 42):
        super().__init__(random_state)
        if strategy not in {"least_confident", "margin", "entropy"}:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.strategy = strategy

    def select(
        self,
        model: xgb.XGBClassifier,
        calibrate,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        probas = model.predict_proba(pool_X)  # (U, C)

        if self.strategy == "least_confident":
            uncertainty = 1.0 - np.max(probas, axis=1)

        elif self.strategy == "margin":
            if probas.shape[1] == 2:
                # for binary, margin = |p1 - p0|
                margin = np.abs(probas[:, 1] - probas[:, 0])
            else:
                # multiclass: p_max - p_second
                top2 = np.sort(probas, axis=1)[:, -2:]  # (U, 2), sorted ascending per row
                margin = top2[:, 1] - top2[:, 0]
            uncertainty = 1.0 - margin

        elif self.strategy == "entropy":
            # explicit axis to avoid confusion
            eps = 1e-12
            uncertainty = entropy(probas + eps, axis=1)

        # pick top-n most uncertain
        if n_samples >= len(pool_X):
            return np.arange(len(pool_X))
        idx = np.argpartition(uncertainty, -n_samples)[-n_samples:]
        # sort for stability (highest first)
        idx = idx[np.argsort(uncertainty[idx])][::-1]
        return idx


# ------------------------- Query By Committee --------------------------

class QueryByCommittee(BaseSelector):
    """Query-by-Committee using vote entropy across a small XGB ensemble."""

    def __init__(self, n_members: int = 5, random_state: int = 42):
        super().__init__(random_state)
        if n_members < 2:
            raise ValueError("n_members must be >= 2")
        self.n_members = n_members

    def _member_configs(self) -> list[dict]:
        rng = self.rng_
        configs = []
        for i in range(self.n_members):
            configs.append(
                dict(
                    n_estimators=int(rng.choice([50, 100, 150, 200])),
                    max_depth=int(rng.choice([3, 4, 5, 6, 7])),
                    learning_rate=float(rng.choice([0.05, 0.1, 0.15, 0.2])),
                    subsample=float(rng.choice([0.7, 0.8, 0.9, 1.0])),
                    colsample_bytree=float(rng.choice([0.7, 0.8, 0.9, 1.0])),
                    random_state=int(self.random_state + i),
                    eval_metric="logloss",
                )
            )
        return configs

    def select(
        self,
        model: xgb.XGBClassifier,
        calibrate,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        # Train a small diverse committee
        committee_probs = []
        for cfg in self._member_configs():
            member = xgb.XGBClassifier(**cfg)
            member.fit(labeled_X, labeled_y)
            committee_probs.append(member.predict_proba(pool_X))
        committee_probs = np.asarray(committee_probs)  # (M, U, C)

        # Vote entropy: distribution over argmax votes across members
        votes = committee_probs.argmax(axis=2)            # (M, U)
        C = committee_probs.shape[2]
        one_hot = np.eye(C, dtype=int)[votes]            # (M, U, C)
        vote_counts = one_hot.sum(axis=0)                # (U, C)
        vote_freq = vote_counts / float(self.n_members)  # (U, C)
        disagreement = entropy(vote_freq + 1e-12, axis=1)

        if n_samples >= len(pool_X):
            return np.arange(len(pool_X))
        idx = np.argpartition(disagreement, -n_samples)[-n_samples:]
        idx = idx[np.argsort(disagreement[idx])][::-1]
        return idx


# ------------------------------ BADGE ---------------------------------

class BADGESelector(BaseSelector):
    """
    BADGE: select a batch via diversity in gradient embeddings.
    BADGE-like selection using probability residuals as 'grad-embeddings'.

    This is a surrogate for models without a final linear feature layer (e.g., XGBoost).
    Original BADGE uses grad wrt final-layer features: g = (p - e_yhat) * phi(x).
    Here we drop phi(x) and use only (p - e_yhat), then run k-means++ seeding.
    """

    def select(
        self,
        model: xgb.XGBClassifier,
        calibrate,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        probas = model.predict_proba(pool_X)  # (U, C)
        yhat = probas.argmax(axis=1)
        G = probas.copy()
        G[np.arange(G.shape[0]), yhat] -= 1.0  # (U, C)

        n = min(n_samples, len(pool_X))
        if n <= 0:
            return np.array([], dtype=int)
        if n >= len(pool_X):
            return np.arange(len(pool_X))

        # k-means++ seeding: returns centers and indices of chosen points
        _, chosen_idx = kmeans_plusplus(G, n_clusters=n, random_state=self.random_state)
        return np.asarray(chosen_idx, dtype=int)


# --------------------------- Learning Loss ----------------------------

class LearningLossSelector(BaseSelector):
    """
    Learning-Loss-inspired selector.
    Trains a small regressor to predict per-sample loss, using OOF targets
    on labeled data to avoid leakage. Queries top predicted-loss pool items.
    """

    def __init__(self, random_state: int = 42):
        super().__init__(random_state)
        self.scaler = StandardScaler()

        # small, fast regressor defined inline to avoid extra deps
        from sklearn.ensemble import GradientBoostingRegressor
        self.LossReg = GradientBoostingRegressor

    def _feature_block(self, X: np.ndarray, model: xgb.XGBClassifier) -> np.ndarray:
        """Handcrafted, cheap features from model outputs + raw stats."""
        probas = model.predict_proba(X)                 # (N, C)
        preds = probas.argmax(axis=1, keepdims=True)    # (N, 1) as class index
        maxp = probas.max(axis=1, keepdims=True)        # (N, 1)
        ent = entropy(probas + 1e-12, axis=1, keepdims=True)  # (N, 1)

        # simple raw feature stats (scale-invariant after StandardScaler)
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, keepdims=True)
        vmin = X.min(axis=1, keepdims=True)
        vmax = X.max(axis=1, keepdims=True)

        return np.hstack([probas, preds, maxp, ent, mean, std, vmin, vmax])

    def _oof_losses(self, model: xgb.XGBClassifier, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute OOF negative log-likelihood targets for the loss regressor."""
        le = LabelEncoder()
        y_enc = le.fit_transform(y)                          # 0..C-1 labels
        n_classes = len(le.classes_)

        # Handle degenerate early rounds gracefully
        if n_classes <= 1 or len(y_enc) < 3:
            # fallback: uniform probs → constant log-loss target
            return np.full(len(y_enc), fill_value=np.log(n_classes if n_classes > 0 else 1.0))

        # Respect the smallest class count
        _, counts = np.unique(y_enc, return_counts=True)
        max_splits = counts.min()
        k = max(2, min(5, int(max_splits)))                 # ensure 2 <= k <= 5 and feasible

        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.random_state)
        oof_prob = np.zeros((len(y_enc), n_classes), dtype=float)

        for tr, va in splitter.split(X, y_enc):
            m = xgb.XGBClassifier(**model.get_xgb_params())
            m.fit(X[tr], y_enc[tr])
            oof_prob[va] = m.predict_proba(X[va])

        p_true = oof_prob[np.arange(len(y_enc)), y_enc]
        return -np.log(np.clip(p_true, 1e-12, 1.0))

    def select(
        self,
        model: xgb.XGBClassifier,
        calibrate,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        # Train loss regressor on OOF targets
        X_feat = self._feature_block(labeled_X, model)
        y_oof = self._oof_losses(model, labeled_X, labeled_y)

        X_feat = self.scaler.fit_transform(X_feat)
        loss_reg = self.LossReg(
            n_estimators=80, max_depth=3, learning_rate=0.1, random_state=self.random_state
        )
        loss_reg.fit(X_feat, y_oof)

        # Predict losses on pool
        Xp_feat = self._feature_block(pool_X, model)
        Xp_feat = self.scaler.transform(Xp_feat)
        pred_loss = loss_reg.predict(Xp_feat)

        if n_samples >= len(pool_X):
            return np.arange(len(pool_X))
        idx = np.argpartition(pred_loss, -n_samples)[-n_samples:]
        idx = idx[np.argsort(pred_loss[idx])][::-1]
        return idx


# ------------------------------ Core-Set -------------------------------

class CoreSetSelector(BaseSelector):
    """
    Core-Set via k-center greedy, incremental & metric-aware.

    Distances are computed between pool points and the growing selected set.
    Use a representation space that matches your task (raw X, SHAP, leaf one-hots, etc.).
    """

    def __init__(self, metric: str = "euclidean", random_state: int = 42):
        super().__init__(random_state)
        self.metric = metric

    def select(
        self,
        model: xgb.XGBClassifier,
        calibrate,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        U = len(pool_X)
        if U == 0 or n_samples <= 0:
            return np.array([], dtype=int)

        # If no labeled data yet, seed with the farthest-from-mean point
        if len(labeled_X) == 0:
            if n_samples >= U:
                return np.arange(U)
            # choose the point farthest from pool mean to start
            mean = pool_X.mean(axis=0, keepdims=True)
            d0 = cdist(pool_X, mean, metric=self.metric).ravel()
            first = int(np.argmax(d0))
            selected = [first]
            candidates = np.setdiff1d(np.arange(U), np.array(selected), assume_unique=True)
            d_min = cdist(pool_X[candidates], pool_X[selected], metric=self.metric).min(axis=1)
        else:
            # initialize min distance to labeled set
            d_min = cdist(pool_X, labeled_X, metric=self.metric).min(axis=1)
            selected = []
            candidates = np.arange(U)

        # greedy k-center
        while len(selected) < min(n_samples, U):
            # pick farthest candidate
            j_rel = int(np.argmax(d_min))
            j = int(candidates[j_rel])
            selected.append(j)

            # remove j from candidates and update d_min vs new point
            keep_mask = np.ones_like(candidates, dtype=bool)
            keep_mask[j_rel] = False
            candidates = candidates[keep_mask]

            if len(candidates) == 0:
                break

            d_new = cdist(pool_X[candidates], pool_X[[j]], metric=self.metric).ravel()
            d_min = np.minimum(d_min[keep_mask], d_new)

        return np.asarray(selected, dtype=int)


# ----------------------- Expected Model Change ------------------------

class ExpectedModelChangeSelector(BaseSelector):
    """
    Tractable EMC proxy: pick points with large gradient norm of CE loss wrt logits.

    For classification, gradient wrt logits is g = p - 1_hot(argmax p).
    We score x by ||g||_2. This correlates with expected model change and is cheap.
    """

    def select(
        self,
        model: xgb.XGBClassifier,
        calibrate,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        probas = model.predict_proba(pool_X)  # (U, C)
        yhat = probas.argmax(axis=1)
        G = probas.copy()
        G[np.arange(G.shape[0]), yhat] -= 1.0
        score = np.linalg.norm(G, axis=1)  # (U,)

        if n_samples >= len(pool_X):
            return np.arange(len(pool_X))
        idx = np.argpartition(score, -n_samples)[-n_samples:]
        idx = idx[np.argsort(score[idx])][::-1]
        return idx
