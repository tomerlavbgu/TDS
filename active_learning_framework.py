"""
Active Learning Framework for XGBoost Regression Comparison

Core framework class that orchestrates the comparison of different
active learning methods with XGBoost regressors.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
import logging

from scipy.integrate import trapezoid
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, brier_score_loss
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import xgboost as xgb
from sklearn.model_selection import train_test_split

from temperature_scaling import TemperatureScaling
from trajectory_al_methods import TrajectoryBasedSelector, TrajectoryBasedSegmentSelector

logger = logging.getLogger('active_learning')

class ActiveLearningFramework:
    """
    Main framework for comparing active learning methods with XGBoost Regression.

    This class provides a unified interface for evaluating different active
    learning strategies, handling data management, model training, and 
    performance tracking across multiple iterations.
    """

    def __init__(self,
                 initial_X: np.ndarray,
                 initial_y: np.ndarray, 
                 pool_X: np.ndarray,
                 pool_y: np.ndarray,
                 test_X: np.ndarray,
                 test_y: np.ndarray,
                 config):
        """
        Initialize the active learning framework.

        Args:
            initial_X: Initial labeled feature matrix
            initial_y: Initial labeled target vector
            pool_X: Pool of unlabeled features
            pool_y: Pool of true labels (for simulation)
            test_X: Test feature matrix  
            test_y: Test target vector
            config: configuration dictionary
        """
        self.selectors = None
        self.initial_X = initial_X.copy()
        self.initial_y = initial_y.copy()
        self.pool_X = pool_X.copy()
        self.pool_y = pool_y.copy()
        self.test_X = test_X.copy()
        self.test_y = test_y.copy()
        self.config = config
        self.random_state = config.get('random_state', 42)

        stratify = self.pool_y if self.config.get('task', 'regression') == 'classification' else None
        self.pool_X, self.val_X, self.pool_y, self.val_y = train_test_split(self.pool_X, self.pool_y, stratify=stratify, test_size=0.1, random_state=self.random_state)

        # Initialize method selectors
        self._initialize_selectors()

        logger.info(f"Initialized framework with {len(initial_X)} initial samples, {len(pool_X)} pool samples, {len(test_X)} test samples")

    def _random_selection(self, pool_X: np.ndarray, batch_size: int) -> np.ndarray:
        """Random sample selection baseline."""
        np.random.seed(self.random_state)
        n_available = len(pool_X)
        n_select = min(batch_size, n_available)
        return np.random.choice(n_available, size=n_select, replace=False)

    def _select_samples(self,
                        method: str,
                        model: xgb.XGBModel,
                        calibrate,
                        labeled_X: np.ndarray,
                        labeled_y: np.ndarray,
                        pool_X: np.ndarray,
                        pool_y: np.ndarray,
                        batch_size: int) -> np.ndarray:
        """Select samples using specified active learning method."""
        if method not in self.selectors:
            raise ValueError(f"Unknown method: {method}")

        selector = self.selectors[method]

        task = self.config.get('task', 'regression')
        try:
            if task == 'classification' or 'trajectory' in method:
                selected_indices = selector.select(
                    model=model,
                    calibrate=calibrate,
                    labeled_X=labeled_X,
                    labeled_y=labeled_y,
                    pool_X=pool_X,
                    pool_y=pool_y,
                    n_samples=batch_size
                )
            else:
                selected_indices = selector.select(
                    model=model,
                    labeled_X=labeled_X,
                    labeled_y=labeled_y,
                    pool_X=pool_X,
                    pool_y=pool_y,
                    n_samples=batch_size
                )
            return selected_indices
        except Exception as e:
            logger.warning(f"Method {method} failed with error: {e}. Using random selection.")
            return self._random_selection(pool_X, batch_size)

    def compare_all_methods(self,
                            methods: Optional[List[str]] = None,
                            n_iterations: int = 5,
                            batch_size: int = 50) -> Dict[str, Dict[str, Any]]:
        """
        Compare multiple active learning methods.

        Args:
            methods: List of method names to compare (None for all)
            n_iterations: Number of iterations per method
            batch_size: Batch size for sample selection

        Returns:
            Dictionary mapping method names to their results
        """
        if methods is None:
            methods = list(self.selectors.keys()) + ['random']

        results = {}
        for method in methods:
            logger.info(f"Comparing method: {method}")
            results[method] = self.evaluate_method(method, n_iterations, batch_size)

        return results

    @staticmethod
    def calculate_aulc(scores):
        """
        Calculate Area Under the Learning Curve (AULC) from loss scores.
        Lower AULC indicates better performance (lower over iterations).
        """
        if len(scores) < 2:
            return np.nan

        # Use trapezoidal integration to calculate area under the curve
        # We want to minimize this area (lower RMSE = better performance)
        x = np.arange(len(scores))
        aulc = trapezoid(scores, x)
        return aulc

    def _initialize_selectors(self):
        raise NotImplementedError

    def evaluate_method(self, method, n_iterations, batch_size):
        raise NotImplementedError


class ActiveLearningFrameworkRegression (ActiveLearningFramework):
    def _initialize_selectors(self):
        """Initialize all active learning method selectors."""
        from advanced_methods_regression import (
            UncertaintySampling,
            QueryByCommittee,
            BADGESelector,
            LearningLossSelector,
            CoreSetSelector,
            ExpectedModelChangeSelector,
            BatchBALDSelector,
            VAALSelector,
            TAVAALSelector,
            GLISTERSelector
        )
        self.selectors = {
            'uncertainty_variance': UncertaintySampling(strategy='prediction_variance'),
            'uncertainty_residual': UncertaintySampling(strategy='absolute_residual'),
            'uncertainty_quantile': UncertaintySampling(strategy='quantile_range'),
            'query_by_committee': QueryByCommittee(n_members=5, random_state=self.random_state),
            'badge': BADGESelector(random_state=self.random_state),
            'learning_loss': LearningLossSelector(random_state=self.random_state),
            'core_set': CoreSetSelector(random_state=self.random_state),
            'expected_model_change': ExpectedModelChangeSelector(),
            'batch_bald': BatchBALDSelector(random_state=self.random_state),
            'vaal': VAALSelector(random_state=self.random_state),
            'tavaal': TAVAALSelector(random_state=self.random_state),
            'glister': GLISTERSelector(random_state=self.random_state),
            'trajectory_based': TrajectoryBasedSelector(config=self.config, task='regression'),
            'trajectory_segment_based': TrajectoryBasedSegmentSelector(config=self.config, task='regression'),
        }

    def evaluate_method(self,
                        method: str,
                        n_iterations: int = 5,
                        batch_size: int = 50) -> Dict[str, Any]:
        """
        Evaluate a single active learning method.

        Args:
            method: Name of the method to evaluate
            n_iterations: Number of active learning iterations
            batch_size: Number of samples to select per iteration

        Returns:
            Dictionary containing evaluation results and metrics
        """
        logger.info(f"Starting evaluation of method: {method}")

        # Initialize data copies for this method
        current_X = self.initial_X.copy()
        current_y = self.initial_y.copy()
        remaining_pool_X = self.pool_X.copy()
        remaining_pool_y = self.pool_y.copy()
        remaining_indices = np.arange(len(remaining_pool_X))

        # Track results across iterations
        results = {
            'method': method,
            'iterations': [],
            'rmse_scores': [],
            'mae_scores': [],
            'r2_scores': [],
            'rmse_scores_test': [],
            'mae_scores_test': [],
            'r2_scores_test': [],
            'rmse_scores_train': [],
            'mae_scores_train': [],
            'r2_scores_train': [],
            'n_labeled': [],
            'selected_indices': [],
            'training_time': [],
            'selection_time': []
        }

        # Perform active learning iterations
        for iteration in range(n_iterations):
            logger.debug(f"  Iteration {iteration + 1}/{n_iterations}")

            # Train model on current labeled data
            import time
            train_start = time.time()
            model = self._train_model(current_X, current_y)
            train_time = time.time() - train_start

            # Evaluate model performance
            rmse, mae, r2 = self._evaluate_model(model, self.val_X, self.val_y)
            rmset, maet, r2t = self._evaluate_model(model, self.test_X, self.test_y)

            # Record results
            results['iterations'].append(iteration)
            results['rmse_scores'].append(rmse)
            results['mae_scores'].append(mae)
            results['r2_scores'].append(r2)
            results['rmse_scores_test'].append(rmset)
            results['mae_scores_test'].append(maet)
            results['r2_scores_test'].append(r2t)
            results['n_labeled'].append(len(current_X))
            results['training_time'].append(train_time)

            logger.info(f"  Iteration {iteration + 1}/{n_iterations} Performance: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")

            # Select next batch (unless last iteration)
            if iteration < n_iterations - 1 and len(remaining_pool_X) > 0:
                select_start = time.time()

                if method == 'random':
                    selected_idx = self._random_selection(remaining_pool_X, batch_size)
                else:
                    selected_idx = self._select_samples(
                        method, model, None, current_X, current_y,
                        remaining_pool_X, remaining_pool_y, batch_size
                    )

                select_time = time.time() - select_start
                results['selection_time'].append(select_time)

                # Update datasets
                if len(selected_idx) > 0:
                    # Add selected samples to labeled set
                    selected_X = remaining_pool_X[selected_idx]
                    selected_y = remaining_pool_y[selected_idx]
                    current_X = np.vstack([current_X, selected_X])
                    current_y = np.hstack([current_y, selected_y])

                    # Remove selected samples from pool
                    mask = np.ones(len(remaining_pool_X), dtype=bool)
                    mask[selected_idx] = False
                    remaining_pool_X = remaining_pool_X[mask]
                    remaining_pool_y = remaining_pool_y[mask]

                    # Track selected indices
                    actual_indices = remaining_indices[selected_idx]
                    results['selected_indices'].extend(actual_indices.tolist())
                    remaining_indices = remaining_indices[mask]

        # Final evaluation metrics
        best_iteration = np.argmin(results['rmse_scores'])
        results['final_rmse'] = results['rmse_scores'][best_iteration]
        results['final_mae'] = results['mae_scores'][best_iteration]
        results['final_r2'] = results['r2_scores'][best_iteration]
        results['final_rmse_test'] = results['rmse_scores_test'][best_iteration]
        results['final_mae_test'] = results['mae_scores_test'][best_iteration]
        results['final_r2_test'] = results['r2_scores_test'][best_iteration]
        results['final_aulc'] = self.calculate_aulc(results['rmse_scores'])
        results['total_labeled'] = results['n_labeled'][np.argmax(results['r2_scores'])]
        results['avg_training_time'] = np.mean(results['training_time'])
        results['avg_selection_time'] = np.mean(results['selection_time']) if results['selection_time'] else 0

        logger.info(f"Completed evaluation of {method}: "
                   f"Final RMSE={results['final_rmse']:.4f}, "
                   f"R²={results['final_r2']:.4f}")

        return results

    def _train_model(self, X: np.ndarray, y: np.ndarray) -> xgb.XGBRegressor:
        """Train XGBoost regressor on given data."""
        model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=self.config.get('n_estimators', 100),
            max_depth=self.config.get('max_depth', 6),
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            enable_categorical=True,
            eval_metric='rmse'
        )
        model.fit(X, y)
        return model

    def _evaluate_model(self, model: xgb.XGBRegressor, X=None, y=None) -> Tuple[float, float, float]:
        """Evaluate model."""

        if X is None:
            X = self.test_X
            y = self.test_y

        y_pred = model.predict(X)

        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)

        return rmse, mae, r2


class ActiveLearningFrameworkClassification (ActiveLearningFramework):
    def __init__(self,
                 initial_X: np.ndarray,
                 initial_y: np.ndarray,
                 pool_X: np.ndarray,
                 pool_y: np.ndarray,
                 test_X: np.ndarray,
                 test_y: np.ndarray,
                 config):
        super().__init__(initial_X, initial_y, pool_X, pool_y, test_X, test_y, config)

    def _initialize_selectors(self):
        """Initialize all active learning method selectors."""
        from advanced_methods_classification import (
            UncertaintySampling,
            QueryByCommittee,
            BADGESelector,
            LearningLossSelector,
            CoreSetSelector,
            ExpectedModelChangeSelector
        )

        self.selectors = {
            'uncertainty_lc': UncertaintySampling(strategy='least_confident'),
            'uncertainty_margin': UncertaintySampling(strategy='margin'),
            'uncertainty_entropy': UncertaintySampling(strategy='entropy'),
            'query_by_committee': QueryByCommittee(n_members=5, random_state=self.random_state),
            'badge': BADGESelector(random_state=self.random_state),
            'learning_loss': LearningLossSelector(random_state=self.random_state),
            'core_set': CoreSetSelector(random_state=self.random_state),
            'expected_model_change': ExpectedModelChangeSelector(),
            'trajectory_based': TrajectoryBasedSelector(config=self.config, task='classification'),
            'trajectory_segment_based': TrajectoryBasedSegmentSelector(config=self.config, task='classification'),
        }

    def evaluate_method(self,
                        method: str,
                        n_iterations: int = 5,
                        batch_size: int = 50) -> Dict[str, Any]:
        """
        Evaluate a single active learning method.

        Args:
            method: Name of the method to evaluate
            n_iterations: Number of active learning iterations
            batch_size: Number of samples to select per iteration

        Returns:
            Dictionary containing evaluation results and metrics
        """
        logger.info(f"Starting evaluation of method: {method}")

        # Initialize data copies for this method
        current_X = self.initial_X.copy()
        current_y = self.initial_y.copy()
        remaining_pool_X = self.pool_X.copy()
        remaining_pool_y = self.pool_y.copy()
        remaining_indices = np.arange(len(remaining_pool_X))

        # Track results across iterations
        results = {
            'method': method,
            'iterations': [],
            'accuracies': [],
            'aucs': [],
            'log_losses': [],
            'brier_losses': [],
            'accuracies_test': [],
            'aucs_test': [],
            'log_losses_test': [],
            'brier_losses_test': [],
            'n_labeled': [],
            'selected_indices': [],
            'training_time': [],
            'selection_time': []
        }

        # Perform active learning iterations
        for iteration in range(n_iterations):
            logger.debug(f"  Iteration {iteration + 1}/{n_iterations}")

            # Train model on current labeled data
            import time
            train_start = time.time()
            model, calibrate = self._train_model(current_X, current_y)
            train_time = time.time() - train_start

            # Evaluate model performance
            accuracy, auc, logloss, brier = self._evaluate_model(model, calibrate, self.val_X, self.val_y)
            accuracy_test, auc_test, logloss_test, brier_test = self._evaluate_model(model, calibrate, self.test_X, self.test_y)

            # Record results
            results['iterations'].append(iteration)
            results['accuracies'].append(accuracy)
            results['aucs'].append(auc)
            results['log_losses'].append(logloss)
            results['brier_losses'].append(brier)
            results['accuracies_test'].append(accuracy_test)
            results['aucs_test'].append(auc_test)
            results['log_losses_test'].append(logloss_test)
            results['brier_losses_test'].append(brier_test)
            results['n_labeled'].append(len(current_X))
            results['training_time'].append(train_time)

            logger.info(f"    Iteration {iteration + 1}/{n_iterations} Performance: Acc={accuracy:.4f}, LL={logloss:.4f}")

            # Select next batch (unless last iteration)
            if iteration < n_iterations - 1 and len(remaining_pool_X) > 0:
                select_start = time.time()

                if method == 'random':
                    selected_idx = self._random_selection(remaining_pool_X, batch_size)
                else:
                    selected_idx = self._select_samples(
                        method, model, calibrate, current_X, current_y,
                        remaining_pool_X, remaining_pool_y, batch_size
                    )

                select_time = time.time() - select_start
                results['selection_time'].append(select_time)

                # Update datasets
                if len(selected_idx) > 0:
                    # Add selected samples to labeled set
                    selected_X = remaining_pool_X[selected_idx]
                    selected_y = remaining_pool_y[selected_idx]

                    current_X = np.vstack([current_X, selected_X])
                    current_y = np.hstack([current_y, selected_y])

                    # Remove selected samples from pool
                    mask = np.ones(len(remaining_pool_X), dtype=bool)
                    mask[selected_idx] = False
                    remaining_pool_X = remaining_pool_X[mask]
                    remaining_pool_y = remaining_pool_y[mask]

                    # Track selected indices
                    actual_indices = remaining_indices[selected_idx]
                    results['selected_indices'].extend(actual_indices.tolist())
                    remaining_indices = remaining_indices[mask]

        # Final evaluation metrics
        best_iteration = np.argmin(results['log_losses'])
        results['final_accuracy'] = results['accuracies'][best_iteration]
        results['final_auc'] = results['aucs'][best_iteration]
        results['final_aulc'] = self.calculate_aulc(results['log_losses'])
        results['final_log_loss'] = results['log_losses'][best_iteration]
        results['final_brier'] = results['brier_losses'][best_iteration]
        results['final_accuracy_test'] = results['accuracies_test'][best_iteration]
        results['final_auc_test'] = results['aucs_test'][best_iteration]
        results['final_log_loss_test'] = results['log_losses_test'][best_iteration]
        results['final_brier_test'] = results['brier_losses_test'][best_iteration]
        results['total_labeled'] = results['n_labeled'][-1]
        results['avg_training_time'] = np.mean(results['training_time'])
        results['avg_selection_time'] = np.mean(results['selection_time']) if results['selection_time'] else 0

        logger.info(f"Completed evaluation of {method}: "
                   f"Final Acc={results['final_accuracy']:.4f}, "
                   f"LL={results['final_log_loss']:.4f}")

        return results

    def _train_model(self, X: np.ndarray, y: np.ndarray) -> tuple[Any, ...]:
        """Train XGBoost model on given data."""
        model = xgb.XGBClassifier(
            n_estimators=self.config.get('n_estimators', 100),
            max_depth=self.config.get('max_depth', 6),
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
        model.fit(X, y)

        p_cal = model.predict_proba(self.val_X)[:, 1]
        calibrator = TemperatureScaling()
        calibrator.fit(p_cal, self.val_y)

        return model, calibrator.predict

    def _evaluate_model(self, model: xgb.XGBClassifier, calibrate, X=None, y=None) -> Tuple[float, ...]:
        if X is None:
            X = self.test_X
            y = self.test_y

        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred_cal = calibrate(y_pred_proba)

        accuracy = accuracy_score(y, y_pred)
        auc = roc_auc_score(y, y_pred_proba)
        logloss = log_loss(y, y_pred_cal)
        brier = brier_score_loss(y, y_pred_cal)

        return accuracy, auc, logloss, brier
