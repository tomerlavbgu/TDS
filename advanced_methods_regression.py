from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Union

import numpy as np
import xgboost as xgb
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

RandomStateLike = Union[int, np.random.RandomState, None]

# --------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------
class BaseSelector(ABC):
    """Pool‑based active‑learning selector interface."""

    def __init__(self, random_state: RandomStateLike = 42):
        if isinstance(random_state, np.random.RandomState):
            self.rng = random_state
        else:
            self.rng = np.random.RandomState(random_state)

    @abstractmethod
    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        """Return indices (relative to *pool*) for the next query batch."""

# --------------------------------------------------------------------
# 1. Uncertainty Sampling
# --------------------------------------------------------------------
class UncertaintySampling(BaseSelector):
    """Classic uncertainty heuristics for regression."""

    SUPPORTED = {"prediction_variance", "absolute_residual", "quantile_range"}

    def __init__(self, strategy: str = "prediction_variance", random_state: RandomStateLike = 42):
        if strategy not in self.SUPPORTED:
            raise ValueError(f"strategy must be one of {self.SUPPORTED}")
        super().__init__(random_state)
        self.strategy = strategy

    # ............................................................

    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        if self.strategy == "prediction_variance":
            score = self._prediction_variance(model, pool_X)
        elif self.strategy == "absolute_residual":
            score = self._absolute_residual(model, labeled_X, labeled_y, pool_X)
        else:
            score = self._quantile_range(model, pool_X)
        return np.argsort(score)[-n_samples:]

    # ............................................................

    @staticmethod
    def _jackknife_matrix(model: xgb.XGBRegressor, X: np.ndarray) -> np.ndarray:
        booster = model.get_booster()
        n_rounds = booster.num_boosted_rounds()
        cumulative = np.zeros(X.shape[0])
        out = np.empty((n_rounds, X.shape[0]))
        for t in range(n_rounds):
            leaf = model.predict(X, iteration_range=(t, t + 1), output_margin=True)
            cumulative += leaf
            out[t] = cumulative
        return out

    def _prediction_variance(self, model: xgb.XGBRegressor, X: np.ndarray) -> np.ndarray:
        try:
            mat = self._jackknife_matrix(model, X)
            return mat.var(axis=0, ddof=1)
        except Exception as err:  # pragma: no cover
            logger.warning("Jack‑knife failed (%s); using noisy fallback.", err)
            base = model.predict(X)
            noise = self.rng.normal(scale=0.1 * base.std(), size=(10, len(base)))
            return np.var(np.vstack([base, base + noise]), axis=0, ddof=1)

    def _absolute_residual(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
    ) -> np.ndarray:
        resid = np.abs(labeled_y - model.predict(labeled_X))
        meta = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=self.rng)
        meta.fit(labeled_X, resid)
        return meta.predict(pool_X)

    def _quantile_range(self, model: xgb.XGBRegressor, X: np.ndarray) -> np.ndarray:
        pred = model.predict(X)
        return np.var(X, axis=1) * (1 + np.abs(pred))

# --------------------------------------------------------------------
# 2. Query by Committee
# --------------------------------------------------------------------
class QueryByCommittee(BaseSelector):
    """Prediction variance across a committee of diverse XGB models."""

    def __init__(self, n_members: int = 5, random_state: RandomStateLike = 42):
        super().__init__(random_state)
        self.n_members = n_members
        self.committee: Optional[List[xgb.XGBRegressor]] = None

    def _spawn_committee(self, base_params: dict, X: np.ndarray, y: np.ndarray) -> List[xgb.XGBRegressor]:
        committee = []
        for _ in range(self.n_members):
            params = base_params.copy()
            params.update(
                {
                    "n_estimators": int(self.rng.choice([50, 100, 150, 200])),
                    "max_depth": int(self.rng.choice([3, 4, 5, 6])),
                    "learning_rate": float(self.rng.choice([0.05, 0.1, 0.2])),
                    "subsample": float(self.rng.choice([0.7, 0.8, 0.9, 1.0])),
                    "colsample_bytree": float(self.rng.choice([0.7, 0.8, 0.9, 1.0])),
                    "random_state": int(self.rng.randint(1, 2 ** 16)),
                }
            )
            m = xgb.XGBRegressor(**params)
            m.fit(X, y)
            committee.append(m)
        return committee

    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        if self.committee is None:
            self.committee = self._spawn_committee(model.get_xgb_params(), labeled_X, labeled_y)
        preds = np.stack([m.predict(pool_X) for m in self.committee])
        return np.argsort(preds.std(axis=0))[-n_samples:]

# --------------------------------------------------------------------
# 3. BADGE for Regression
# --------------------------------------------------------------------
class BADGESelector(BaseSelector):
    """Batch Active learning by Diverse Gradient Embeddings (regression)."""

    def __init__(self, standardise: bool = True, random_state: RandomStateLike = 42):
        super().__init__(random_state)
        self.standardise = standardise
        self.scaler: Optional[StandardScaler] = None

    # ............................................................

    def _predictive_std(self, model: xgb.XGBRegressor, X: np.ndarray) -> np.ndarray:
        var = UncertaintySampling("prediction_variance", self.rng)._prediction_variance(model, X)
        return np.sqrt(var + 1e-12)

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        if not self.standardise:
            return X
        if self.scaler is None:
            self.scaler = StandardScaler().fit(X)
        return self.scaler.transform(X)

    def _gradient_embeddings(self, model: xgb.XGBRegressor, X: np.ndarray) -> np.ndarray:
        sigma = self._predictive_std(model, X)[:, None]
        return sigma * self._standardise(X)

    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        G = self._gradient_embeddings(model, pool_X)
        k = min(n_samples, len(pool_X))
        km = KMeans(n_clusters=k, init="k-means++", n_init=1, random_state=self.rng).fit(G)
        centres = km.cluster_centers_
        dist = cdist(centres, G)
        closest = dist.argmin(axis=1)
        selected, seen = [], set()
        for idx in closest:
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
            if len(selected) == n_samples:
                break
        if len(selected) < n_samples:
            leftovers = np.setdiff1d(np.arange(len(pool_X)), selected, assume_unique=True)
            extra = self.rng.choice(leftovers, size=n_samples - len(selected), replace=False)
            selected.extend(extra.tolist())
        return np.asarray(selected)

# --------------------------------------------------------------------
# 4. Learning Loss
# --------------------------------------------------------------------
class LearningLossSelector(BaseSelector):
    """Meta‑regressor on squared error."""

    def __init__(self, random_state: RandomStateLike = 42):
        super().__init__(random_state)
        self.meta = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=self.rng)
        self.scaler = StandardScaler()

    def _features(self, X: np.ndarray, model: xgb.XGBRegressor) -> np.ndarray:
        pred = model.predict(X)
        return np.column_stack(
            [
                pred,
                pred / (pred.std() + 1e-8),
                X.mean(axis=1),
                X.std(axis=1),
                X.min(axis=1),
                X.max(axis=1),
            ]
        )

    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        feats_lab = self._features(labeled_X, model)
        self.meta.fit(
            self.scaler.fit_transform(feats_lab),
            (labeled_y - model.predict(labeled_X)) ** 2,
        )
        scores = self.meta.predict(self.scaler.transform(self._features(pool_X, model)))
        return np.argsort(scores)[-n_samples:]

# --------------------------------------------------------------------
# 5. Core‑Set Selector
# --------------------------------------------------------------------
class CoreSetSelector(BaseSelector):
    """Memory‑efficient k‑center greedy."""

    def __init__(self, random_state: RandomStateLike = 42):
        super().__init__(random_state)

    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        all_X = np.vstack([labeled_X, pool_X])
        n_labeled = len(labeled_X)
        selected_mask = np.zeros(all_X.shape[0], dtype=bool)
        selected_mask[:n_labeled] = True
        min_dist = pairwise_distances(all_X, all_X[selected_mask]).min(axis=1)
        choices = []
        for _ in range(n_samples):
            idx = np.argmax(min_dist)
            choices.append(idx)
            selected_mask[idx] = True
            new_d = pairwise_distances(all_X, all_X[idx : idx + 1]).ravel()
            min_dist = np.minimum(min_dist, new_d)
        return np.asarray([i - n_labeled for i in choices if i >= n_labeled])[:n_samples]

# --------------------------------------------------------------------
# 6. Expected Model Change
# --------------------------------------------------------------------
class ExpectedModelChangeSelector(BaseSelector):
    """Retrain‑based expected Δprediction selector."""

    def __init__(self, random_state: RandomStateLike = 42):
        super().__init__(random_state)

    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        base_pred = model.predict(pool_X)
        changes: List[tuple[int, float]] = []
        base_params = model.get_xgb_params()
        subset = self.rng.choice(len(pool_X), size=min(len(pool_X), 50), replace=False)
        std_y = labeled_y.std()
        for i in subset:
            x_i = pool_X[i : i + 1]
            targets = [base_pred[i] - std_y, base_pred[i] + std_y]
            deltas = []
            for t in targets:
                new_X = np.vstack([labeled_X, x_i])
                new_y = np.hstack([labeled_y, t])
                clone = xgb.XGBRegressor(**base_params)
                clone.fit(new_X, new_y)
                deltas.append(np.mean(np.abs(clone.predict(pool_X) - base_pred)))
            changes.append((i, np.mean(deltas)))
        changes.sort(key=lambda x: x[1], reverse=True)
        return np.asarray([idx for idx, _ in changes[:n_samples]])

# --------------------------------------------------------------------
# 7. BatchBALD Selector
# --------------------------------------------------------------------
class BatchBALDSelector(BaseSelector):
    """
    Approximate BatchBALD for regression with tree‑dropout MC sampling.
    """

    def __init__(self, n_mc: int = 20, dropout_rate: float = 0.15, random_state: RandomStateLike = 42):
        super().__init__(random_state)
        self.n_mc = n_mc
        self.dropout_rate = dropout_rate

    # ............................................................
    # MC predictive draws using *tree dropout* as a cheap posterior proxy
    # ............................................................
    def _mc_predictions(self, model: xgb.XGBRegressor, X: np.ndarray) -> np.ndarray:
        booster = model.get_booster()
        n_rounds = booster.num_boosted_rounds()
        keep_size = max(1, int((1 - self.dropout_rate) * n_rounds))
        draws = []
        for _ in range(self.n_mc):
            keep = set(self.rng.choice(n_rounds, size=keep_size, replace=False))
            out = np.zeros(X.shape[0])
            for t in range(n_rounds):
                if t in keep:
                    out += model.predict(X, iteration_range=(t, t + 1), output_margin=True)
            draws.append(out)
        return np.asarray(draws)  # (n_mc, N)

    # ............................................................
    # Main selection routine
    # ............................................................
    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        # 1. MC draws & marginal MI score per candidate ---------------------------------
        preds = self._mc_predictions(model, pool_X)  # (M, N)
        var_model = preds.var(axis=0, ddof=1)  # σ²_model(x)
        # Homoscedastic noise estimate from the labelled residuals
        noise_var = np.var(labeled_y - model.predict(labeled_X)) + 1e-12
        mi = 0.5 * np.log1p(var_model / noise_var)  # scalar per candidate

        # 2. Pairwise distances in predictive space for diversity ------------------------
        if n_samples == 1:
            return np.array([int(np.argmax(mi))])

        dist = pairwise_distances(preds.T, metric="euclidean")  # (N, N)
        selected: list[int] = [int(np.argmax(mi))]
        candidates = np.arange(pool_X.shape[0])
        mask = np.ones_like(candidates, dtype=bool)
        mask[selected[0]] = False

        for _ in range(1, n_samples):
            # min distance of each point to the current batch
            min_d = dist[candidates][:, selected].min(axis=1) + 1e-6  # avoid 0
            score = mi * min_d  # joint relevance × novelty
            score[~mask] = -np.inf  # already picked → -∞
            nxt = int(np.argmax(score))
            selected.append(nxt)
            mask[nxt] = False

        return np.asarray(selected)

# --------------------------------------------------------------------
# 8. VAAL & TA-VAAL (lightweight proxy)
# --------------------------------------------------------------------
class VAALSelector(BaseSelector):
    """
    Lightweight VAAL proxy for tabular data.

    Trains a PCA "autoencoder" on the labeled set to model the current
    data manifold. Reconstruction error serves as an OOD score. Higher
    reconstruction error implies less coverage by the current labeled
    data -> higher acquisition priority.
    """

    def __init__(self, n_components: float = 0.95, random_state: RandomStateLike = 42):
        super().__init__(random_state)
        self.pca = PCA(n_components=n_components, random_state=self.rng)
        self.fitted = False

    def _recon_error(self, X: np.ndarray) -> np.ndarray:
        rec = self.pca.inverse_transform(self.pca.transform(X))
        return ((X - rec) ** 2).mean(axis=1)

    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        if not self.fitted:
            self.pca.fit(labeled_X)
            self.fitted = True
        err = self._recon_error(pool_X)
        return np.argsort(err)[-n_samples:]

class TAVAALSelector(VAALSelector):
    """
    Temperature-annealed VAAL: scales reconstruction error by predictive
    uncertainty so that the score = recon_err * std_pred.
    """

    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        if not self.fitted:
            self.pca.fit(labeled_X)
            self.fitted = True
        recon = self._recon_error(pool_X)
        std_pred = np.sqrt(
            UncertaintySampling("prediction_variance", self.rng)._prediction_variance(model, pool_X)
            + 1e-12
        )
        score = recon * std_pred
        return np.argsort(score)[-n_samples:]

# --------------------------------------------------------------------
# 9. GLISTER Selector
# --------------------------------------------------------------------
class GLISTERSelector(BaseSelector):
    """
    Gradient matching subset selection (simplified for tree ensembles).

    Computes per‑sample first‑order gradients g_i ≈ (y_hat_i - \hat{y}) * x_i
    and greedily selects points that maximise similarity to the mean
    gradient over the labeled set.
    """

    # ............................................................
    # Gradient embedding helper
    # ............................................................
    def _gradient_embed(
        self,
        model: xgb.XGBRegressor,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        surrogate_mean: float = 0.0,
    ) -> np.ndarray:
        """Return L2‑normalised first‑order gradient surrogates (n, d)."""
        pred = model.predict(X)  # ŷ
        if y is not None:
            residual = (y - pred)
        else:  # unlabeled → use centred predictions as a proxy residual
            residual = (pred - surrogate_mean)
        grad = residual[:, None] * X  # first‑order term
        norm = np.linalg.norm(grad, axis=1, keepdims=True) + 1e-12
        return grad / norm  # row‑wise unit vectors

    # ............................................................
    # Main selection routine
    # ............................................................
    def select(
        self,
        model: xgb.XGBRegressor,
        labeled_X: np.ndarray,
        labeled_y: np.ndarray,
        pool_X: np.ndarray,
        pool_y: np.ndarray,  # unused (unlabelled)
        n_samples: int,
    ) -> np.ndarray:
        # Pre‑compute statistics ----------------------------------------------------------
        surrogate_mean = model.predict(pool_X).mean()  # for unlabeled residual proxy
        G_pool = self._gradient_embed(model, pool_X, y=None, surrogate_mean=surrogate_mean)
        G_lab = self._gradient_embed(model, labeled_X, y=labeled_y)
        g_target = G_lab.mean(axis=0)  # (d,)
        g_target /= np.linalg.norm(g_target) + 1e-12

        # Greedy cosine‑similarity maximisation -------------------------------------------
        selected: list[int] = []
        mask = np.ones(len(pool_X), dtype=bool)
        for _ in range(n_samples):
            scores = G_pool @ g_target  # cosine since rows are unit‑norm
            scores[~mask] = -np.inf
            idx = int(np.argmax(scores))
            selected.append(idx)
            mask[idx] = False
            # Update g_target := mean( label_gradients ∪ selected_pool_gradients )
            g_target = (g_target * (len(selected) - 1) + G_pool[idx]) / len(selected)
            g_target /= np.linalg.norm(g_target) + 1e-12
        return np.asarray(selected)
