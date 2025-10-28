"""
Trajectory-based Active Learning Methods

Implementation of trajectory-based difficulty scoring method.
"""

import numpy as np
import logging

import pandas as pd
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import xgboost as xgb
from sklearn.metrics import pairwise_distances

from trajectory import TrajectoryRankerRegression, TrajectoryRankerBinaryClassification

logger = logging.getLogger('active_learning')

class TrajectoryBasedSelector:
    """
    Trajectory-based sample difficulty scoring.

    Analyzes the evolution of predictions across XGBoost trees to identify
    samples with complex learning dynamics.
    """

    def __init__(self, config, task):
        self.config = config
        self.task = task
        random_state = config.get('random_state', 42)
        self.random_state = random_state
        np.random.seed(random_state)
        self.trajectory_ranker = None
        mix_until = config.get('mix_until', -1)
        self.mix_until = mix_until
        mix_alpha = config.get('mix_alpha', .5)
        self.mix_alpha = mix_alpha
        mix_gamma = config.get('mix_gamma', 1.5)
        self.mix_gamma = mix_gamma
        mix_metric = config.get('mix_metric', 'kcenter')
        self.mix_metric = mix_metric
        self.iteration = 0

    def preprocess(self,
                   model: xgb.XGBModel,
                   calibrate,
                   labeled_X: np.ndarray,
                   labeled_y: np.ndarray,
                   pool_X: np.ndarray,
                   pool_y: np.ndarray):

        if self.task == 'classification':
            self.trajectory_ranker = TrajectoryRankerBinaryClassification(model, calibrate, config=self.config)
        else:
            self.trajectory_ranker = TrajectoryRankerRegression(model, config=self.config)
        self.trajectory_ranker.train_trajectory_ranks(labeled_X, labeled_y, labeled_X, labeled_y, save=False)
        scores = self.trajectory_ranker.predict(pool_X, pool_y)
        return scores

    def select(self,
               model: xgb.XGBModel,
               calibrate,
               labeled_X: np.ndarray,
               labeled_y: np.ndarray,
               pool_X: np.ndarray,
               pool_y: np.ndarray,
               n_samples: int) -> np.ndarray:
        """
        Select samples based on trajectory-based difficulty scoring.

        Args:
            model: Trained XGBoost model
            calibrate: Trained calibration model
            labeled_X: Labeled feature matrix
            labeled_y: Labeled target vector
            pool_X: Pool of unused samples
            pool_y: Labels of unused samples
            n_samples: Number of samples to select

        Returns:
            Array of selected sample indices
        """
        logger.debug("Computing trajectory-based difficulty scores")
        self.iteration += 1
        scores = self.preprocess(model, calibrate, labeled_X, labeled_y, pool_X, pool_y)

        if self.iteration <= self.mix_until:
            if self.mix_gamma > 0:
                self.mix_alpha = (self.iteration / self.mix_until)  ** self.mix_gamma
            n_hard = int(np.round(self.mix_alpha * n_samples))
            hard_ids = self.select_hard_ids(model, scores, labeled_X, labeled_y, pool_X, pool_y, n_hard)
            difficult_indices = self.select_mixed_difficulty_representativeness(hard_ids, labeled_X, pool_X, n_samples)
        else:
            difficult_indices = np.argsort(scores)[-n_samples:]

        return difficult_indices

    def select_hard_ids(self,
                        model: xgb.XGBModel,
                        scores: np.ndarray,
                        labeled_X: np.ndarray,
                        labeled_y: np.ndarray,
                        pool_X: np.ndarray,
                        pool_y: np.ndarray,
                        n_hard: int) -> np.ndarray:
        if self.task == 'regression' or not self.config.get('stratify_pool', True):
            return np.argpartition(-scores, n_hard)[:n_hard]  # top-α hardest
        else:
            return self.select_by_class_stratified_difficulty(pool_y, n_hard, scores)


    @staticmethod
    def select_by_class_stratified_difficulty(
        pool_y,
        n_samples,
        difficulty_scores,
        random_state: int = 0,
    ):
        """
        Binary classification.
        Select n_samples from pool_X stratified by the *pool's* class balance
        and, within each class, by highest difficulty_scores.

        Returns
        -------
        idx : np.ndarray of shape (n_samples,)  -- indices into pool_X
        """
        rng = np.random.RandomState(random_state)

        # --- basic guards ---
        N = len(pool_y)
        if n_samples >= N:
            return np.arange(N)

        pool_y = np.asarray(pool_y)
        diff = np.asarray(difficulty_scores, dtype=float)
        # Put NaNs at the bottom
        diff = np.where(np.isfinite(diff), diff, -np.inf)

        # --- class quotas via Hamilton's (largest remainder) method ---
        classes, counts = np.unique(pool_y, return_counts=True)
        if len(classes) != 2:
            raise ValueError("This function assumes binary classification (2 classes).")

        proportions = counts / counts.sum()
        exact = proportions * n_samples
        base = np.floor(exact).astype(int)
        remainder = n_samples - base.sum()
        # allocate remaining items to classes with largest fractional parts
        frac = exact - base
        order = np.argsort(-frac)  # descending by fractional part
        base[order[:remainder]] += 1
        quotas = dict(zip(classes.tolist(), base.tolist()))

        # --- select within each class by difficulty ---
        chosen = []
        taken = np.zeros(N, dtype=bool)

        # first pass: take up to the quota for each class
        for cls in classes:
            cls_idx = np.where(pool_y == cls)[0]
            if cls_idx.size == 0 or quotas[cls] == 0:
                continue
            # sort this class by difficulty, high -> low
            order = np.argsort(-diff[cls_idx])
            pick = cls_idx[order[:quotas[cls]]]
            chosen.extend(pick.tolist())
            taken[pick] = True

        # If any class had fewer than its quota (rare), backfill by global difficulty
        if len(chosen) < n_samples:
            remaining = np.where(~taken)[0]
            if remaining.size > 0:
                order = np.argsort(-diff[remaining])
                fill = remaining[order[: (n_samples - len(chosen))]]
                chosen.extend(fill.tolist())

        # final: if we somehow over-selected, trim globally by difficulty
        chosen = np.array(chosen, dtype=int)
        if chosen.size > n_samples:
            order = np.argsort(-diff[chosen])
            chosen = chosen[order[:n_samples]]

        return chosen

    def select_mixed_difficulty_representativeness(
        self,
        hard_ids: np.ndarray,
        X_labeled: np.ndarray,
        X_pool: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        """
        Pick α·n hardest points (trajectory-based difficulty) +
        (1 − α)·n most representative points (k-center or density).

        Parameters
        ----------
        hard_ids: (N,) array
            Difficult samples from the pool.
        X_labeled: (L, d) array
            Feature matrix of the labelled set (used as initial centers for k-center).
        X_pool: (U, d) array
            Unlabelled pool to choose from.
        n_samples : int
            Total number of points to return.

        Returns
        -------
        np.ndarray
            Indices **into X_pool** of length `n_samples`.
        """
        rng = np.random.default_rng(self.random_state)

        # ---------- 2. Representativeness ----------
        rep_ids = np.empty(0, dtype=int)
        n_hard = len(hard_ids)
        if n_hard < n_samples:
            n_rep = n_samples - n_hard

            # 2a. Prepare embeddings for distance / density.
            Z_pool = X_pool
            Z_lab  = X_labeled

            if self.mix_metric == "kcenter":
                rep_ids = self._kcenter_greedy(Z_lab, Z_pool, hard_ids, n_rep, rng)
            elif self.mix_metric == "density":
                rep_ids = self._density_knn(Z_pool, hard_ids, n_rep)
            elif self.mix_metric == "random":
                rep_ids = self._random(Z_pool, hard_ids, n_rep)
            else:
                raise ValueError(f"Unknown metric '{self.mix_metric}'")

        return np.concatenate([hard_ids, rep_ids])

    # ---------------------------------------------------------------------
    # Helper : simple k-center greedy (farthest-point) ---------------------
    @staticmethod
    def _kcenter_greedy(Z_lab, Z_pool, preselected, k, rng):
        """Return `k` pool indices maximising minimum distance to labelled+preselected."""
        # Distance to current centres (labelled ∪ hard)
        current = np.concatenate([np.full(len(Z_lab), -1), preselected])
        centres = np.vstack([Z_lab, Z_pool[preselected]])

        # pre-compute for speed
        dist_to_centres = pairwise_distances(Z_pool, centres, metric="euclidean")
        min_dist = dist_to_centres.min(axis=1)

        sel = []
        for _ in range(k):
            # exclude already picked ids
            min_dist[preselected] = -np.inf
            if sel:
                min_dist[sel] = -np.inf
            # pick the farthest point
            next_idx = np.argmax(min_dist)
            sel.append(next_idx)
            # update distances
            new_d = pairwise_distances(Z_pool, Z_pool[next_idx][None, :]).ravel()
            min_dist = np.minimum(min_dist, new_d)

        return np.array(sel, dtype=int)

    # ---------------------------------------------------------------------
    # Helper : density by inverse k-NN distance ---------------------------
    @staticmethod
    def _density_knn(Z_pool, exclude_ids, k):
        """Return top-`k` densest pool indices (smallest average 10-NN distance)."""
        from sklearn.neighbors import NearestNeighbors

        nn = NearestNeighbors(n_neighbors=11, algorithm="auto").fit(Z_pool)
        dists, _ = nn.kneighbors(Z_pool, n_neighbors=11)
        density = 1.0 / (dists[:, 1:].mean(axis=1) + 1e-12)  # skip self-distance

        # mask out excluded ids
        density[exclude_ids] = -np.inf
        return np.argpartition(-density, k)[:k]

    @staticmethod
    def _random(Z_pool, exclude_ids, k):
        """Return random`k` pool indices."""
        available_indices = np.setdiff1d(np.arange(len(Z_pool)), exclude_ids)
        if len(available_indices) < k:
            return available_indices
        return np.random.choice(available_indices, size=k, replace=False)


class TrajectoryBasedSegmentSelector (TrajectoryBasedSelector):
    def __init__(self, config, task):
        super().__init__(config, task)
        self.n_fi = self.config.get('n_fi', 10)

    def select_hard_ids(self,
                        model: xgb.XGBModel,
                        scores: np.ndarray,
                        labeled_X: np.ndarray,
                        labeled_y: np.ndarray,
                        pool_X: np.ndarray,
                        pool_y: np.ndarray,
                        n_samples: int) -> np.ndarray:
        """
        Select samples based on their feature values
        """

        dfw = self.analyze_segments(model, labeled_X, labeled_y)
        feature_names = [f'f{i}' for i in range(1, labeled_X.shape[1] + 1)]
        df = pd.DataFrame(pool_X, columns=feature_names)
        df['id'] = np.arange(len(df))
        df['score'] = scores
        df.sort_values(by='score', ascending=False, inplace=True)

        X_weak = None
        for c in dfw.cluster.unique():
            dfwc = dfw[dfw.cluster == c]
            dfuc = df.copy()
            for fi in range(self.n_fi):
                f = dfwc[dfwc.fi == fi].feature.values[0]
                low = dfwc[dfwc.fi == fi].low.values[0]
                high = dfwc[dfwc.fi == fi].high.values[0]
                dfuc = dfuc[(dfuc[f] >= low) & (dfuc[f] <= high)]
            X_weak = pd.concat([X_weak, dfuc]) if X_weak is not None else dfuc

        X_weak.drop_duplicates(inplace=True)
        difficult_indices = X_weak.head(n_samples).id.values

        return difficult_indices

    def analyze_segments(self,
                         model: xgb.XGBModel,
                         labeled_X: np.ndarray,
                         labeled_y: np.ndarray) -> pd.DataFrame:
        """
        Analyze weak segments as feature value ranges
        """

        scores = self.trajectory_ranker.predict(labeled_X, labeled_y)
        top = len(labeled_X) // 5
        difficult_indices = np.argsort(scores)[-top:]
        X_weak = labeled_X[difficult_indices]
        y_weak = labeled_y[difficult_indices]
        y_pred = model.predict(X_weak)
        clusterer = self.cluster_samples(model, X_weak)
        feature_names = [f'f{i}' for i in range(1, X_weak.shape[1] + 1)]
        # X_matrix = xgb.DMatrix(X_weak, feature_names=list(feature_names))
        # shap_values = model.get_booster().predict(X_matrix, pred_contribs=True)[:, :-1]
        fi = model.get_booster().get_score(importance_type='gain')
        fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
        fi = [x[0] for x in fi]

        cluster_metrics = None
        n_clusters = self.config.get('n_clusters', 4)
        dffi = None

        for c in range(n_clusters):
            mask = clusterer.labels_ == c
            Xc = X_weak[mask]
            yc = y_weak[mask]
            rmse = metrics.root_mean_squared_error(yc, y_pred[mask])

            a = np.array([c, rmse])
            if cluster_metrics is None:
                cluster_metrics = a
            else:
                cluster_metrics = np.vstack((cluster_metrics, a))

            dffic = pd.DataFrame({'cluster': c, 'ratio': len(Xc) / len(X_weak), 'rmse': rmse, 'fi': range(self.n_fi), 'feature': fi[:self.n_fi]})
            dfc = pd.DataFrame(Xc, columns=feature_names)
            dffic[['low', 'high']] = dffic.apply(lambda x: self.feature_range(dfc, x), axis=1)
            dffi = pd.concat([dffi, dffic])

        dffi['cluster'] = dffi['cluster'].astype(int)
        dffi = dffi.sort_values(by=['rmse', 'fi'], ascending=[False, True])
        return dffi

    @staticmethod
    def feature_range(df, feature):
        l = 0.   # .1 if feature.ratio > .1 else .05
        h = 1.   # .9 if feature.ratio > .1 else .95
        dfr = df.quantile([l, h]).T

        low = dfr.loc[feature.feature].loc[l]
        high = dfr.loc[feature.feature].loc[h]
        return pd.Series({'low': low, 'high': high})

    def cluster_samples(self, model: xgb.XGBModel, X: np.ndarray):
        feature_names = [f'f{i}' for i in range(1, X.shape[1] + 1)]
        model.get_booster().feature_names = feature_names
        X_matrix = xgb.DMatrix(X, feature_names=list(feature_names))
        shap = model.get_booster().predict(X_matrix, pred_contribs=True)[:, :-1]
        pca = PCA(n_components=self.config.get('pca_components', 5), random_state=0)
        X_pca = pca.fit_transform(shap)
        kmeanModel = KMeans(n_clusters=self.config.get('n_clusters', 4), n_init='auto', verbose=0, random_state=42)
        kmeanModel.fit(X_pca)
        return kmeanModel

