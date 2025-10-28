"""
---------------------------------------------------------------------------
Produces per-sample difficulty scores:

1. kDN_reg      – |y_i – avg_k(y_neighbours)|
2. RF_var       – variance across trees in a Random-Forest Regressor
3. Cook_distance    – classical influence measure from OLS
4. QRF_PI_width     –  (q_high – q_low)  prediction-interval width from a
             Quantile Regression Forest (here 90 % PI)
---------------------------------------------------------------------------
"""
import json
import logging

import numpy as np
import optuna
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm

from active_learning_framework import ActiveLearningFrameworkRegression as ActiveLearningFramework
from data_loader import DatasetLoaderRegression
from trajectory import TrajectoryRankerRegression
from trajectory_al_methods import TrajectoryBasedSelector
from utils import setup_logging


# ------------------------------------------------------------------ #
# 1. k-Difference Neighbours (local target inconsistency)
# ------------------------------------------------------------------ #
def kdn_reg(X: np.ndarray, y: np.ndarray, k: int = 10, random_state: int = 0):
  nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
  nn.fit(X)
  # first neighbour is the point itself – discard it
  neigh_idx = nn.kneighbors(return_distance=False)[:, 1:]
  local_mean = y[neigh_idx].mean(1)
  return np.abs(y - local_mean)


# ------------------------------------------------------------------ #
# 2. Random-Forest predictive variance
# ------------------------------------------------------------------ #
def rf_variance(X: np.ndarray, y: np.ndarray,
                n_estimators: int = 200, max_depth: int = None,
                random_state: int = 0):
  rf = RandomForestRegressor(n_estimators=n_estimators,
                             max_depth=max_depth,
                             n_jobs=-1,
                             oob_score=False,
                             random_state=random_state)
  rf.fit(X, y)
  # shape: (n_trees, n_samples)
  all_tree_preds = np.vstack([t.predict(X) for t in rf.estimators_])
  return all_tree_preds.var(0, ddof=1)


# ------------------------------------------------------------------ #
# 3. Cook’s distance from classical linear regression
# ------------------------------------------------------------------ #
def cooks_distance(X: np.ndarray, y: np.ndarray):
  X_const = sm.add_constant(X, has_constant="add")
  model = sm.OLS(y, X_const).fit()
  # get_influence uses the training data – OK because diff. score is
  # diagnostic, not predictive.  (Drop-one-out is internal.)
  infl = model.get_influence()
  return infl.cooks_distance[0]      # cooks_distance = (values, p-values)


# ------------------------------------------------------------------ #
# 4. Quantile-Forest prediction-interval width
# ------------------------------------------------------------------ #
def rf_pi_width(X: np.ndarray, y: np.ndarray, quantiles=(0.05, 0.95), n_estimators: int = 200, max_depth: int | None = None, random_state: int = 0):
  rf = RandomForestRegressor(
      n_estimators=n_estimators,
      max_depth=max_depth,
      n_jobs=-1,
      bootstrap=True,
      random_state=random_state,
  )
  rf.fit(X, y)

  # shape → (n_trees, n_samples)
  preds = np.vstack([t.predict(X) for t in rf.estimators_])

  low  = np.quantile(preds, quantiles[0], axis=0)
  high = np.quantile(preds, quantiles[1], axis=0)
  return high - low


# ------------------------------------------------------------------ #
# Convenience wrapper
# ------------------------------------------------------------------ #
def compute_difficulty_baselines(X_train, y_train, *, k=10, n_estimators=200, q_low=0.05, q_high=0.95, random_state=0):
  X_train = np.asarray(X_train)
  y_train = np.asarray(y_train).ravel()

  scores = pd.DataFrame(index=np.arange(len(X_train)))

  scores["kDN_reg"]     = kdn_reg(X_train, y_train, k=k, random_state=random_state)
  scores["RF_var"]    = rf_variance(X_train, y_train, n_estimators=n_estimators, random_state=random_state)
  scores["Cook_distance"] = cooks_distance(X_train, y_train)
  scores["QRF_PI_width"]  = rf_pi_width(X_train, y_train, quantiles=(q_low, q_high), n_estimators=n_estimators, random_state=random_state)

  return scores

def calc_difficulty_metrics(dataset_name, diff_scores, errors, verbose=False):
    # 1.  Build a boolean mask: True for rows with *no* NaNs
    mask = diff_scores.notna().all(axis=1)

    # 2.  Apply it to both structures
    diff_scores   = diff_scores[mask].reset_index(drop=True)  # DataFrame without NaN-rows
    errors  = errors[mask.values]                 # NumPy array, same rows kept

    if verbose: print("\nPearson / Spearman vs |error|")
    ret = []
    for col in diff_scores:
      try:
        r = pearsonr(diff_scores[col], errors)[0]
        ρ = spearmanr(diff_scores[col], errors)[0]
        if verbose: print(f"{col:15s}:  r={r:6.3f}   ρ={ρ:6.3f}")
        ret.append({'dataset': dataset_name, 'method': col, 'pearson': r, 'spearman': ρ})
      except:
        Exception('calc_difficulty_metrics Error!')

    return pd.DataFrame(ret)

def init_experiment(config):
    # 1. Load the dataset using load_benchmark_dataset
    dataset_loader = DatasetLoaderRegression(config)
    X_train, X_test, y_train, y_test, X_cal, y_cal = dataset_loader.load_benchmark_dataset()

    framework = ActiveLearningFramework(
        initial_X=X_train,
        initial_y=y_train,
        pool_X=X_cal,
        pool_y=y_cal,
        test_X=X_test,
        test_y=y_test,
        config=config,
    )

    model = framework._train_model(X_train, y_train)
    return model, X_train, y_train, X_cal, y_cal, X_test, y_test

def get_trajectory_difficulty(config, model, X_train, y_train, X_cal, y_cal, X_test, y_test):
    trajectory_ranker = TrajectoryRankerRegression(model, config=config)
    trajectory_ranker.train_trajectory_ranks(X_train, y_train, X_cal, y_cal)
    scores = trajectory_ranker.predict(X_test, y_test)
    y_hat = model.predict(X_test)
    errors = (y_test - y_hat) ** 2
    r = pearsonr(scores, errors)[0]
    ρ = spearmanr(scores, errors)[0]

    return r, ρ

def compare_difficulty_scores(dataset_name: str, config_override=None) -> pd.DataFrame:
    """
    Compare different difficulty scoring methods for a specific dataset.

    Args:
        dataset_name: Name of the dataset to analyze
        config_override: Override config parameters (optional)

    Returns:
        DataFrame with correlation results for each difficulty method
    """
    # Load default config
    with open('config_example.json', 'r') as f:
      config = json.load(f)
    config.update({'dataset': dataset_name})
    # Override config by config_override
    if config_override is not None:
        config.update(config_override)

    model, X_train, y_train, X_cal, y_cal, X_test, y_test = init_experiment(config)

    trajectory_ranker = TrajectoryRankerRegression(model, config=config)
    trajectory_ranker.train_trajectory_ranks(X_train, y_train, X_cal, y_cal)
    diff_scores = compute_difficulty_baselines(X_test, y_test, random_state=42)
    # diff_scores = pd.DataFrame(index=np.arange(len(X_test)))
    diff_scores['trajectory_rank'] = trajectory_ranker.predict(X_test, y_test)
    y_hat = model.predict(X_test)
    errors = (y_test - y_hat) ** 2

    return calc_difficulty_metrics(dataset_name, diff_scores, errors, verbose=True)

def search_hyperparam_optuna(dataset_name, config_override=None):

    def objective(trial):
      params = {
        'delta': trial.suggest_float('delta', .005, .2, step=.005),
        'head_size': trial.suggest_float('head_size', .01, .3, step=.01),
        'tail_size': trial.suggest_float('tail_size', .001, .1, step=.001),
        'trim_to': trial.suggest_int('trim_to', 100, 500, step=100),
        'compress_to': trial.suggest_categorical('compress_to', [100, 200, 300]),
      }
      params['compress_to'] = min(params['compress_to'], params['trim_to'])

      config.update(params)
      r, ρ = get_trajectory_difficulty(config, model, X_train, y_train, X_cal, y_cal, X_test, y_test)

      return ρ

    # Optional: detailed per-trial log line
    def log_callback(s: optuna.Study, t: optuna.trial.FrozenTrial):
        res = t.params
        res['spearman'] = t.value
        results.append(res)

    config = json.load(open('config_example_regression.json'))
    config.update({'dataset': dataset_name,
                   'save_plots': False,
                   'verbose': False,
                   'results_dir': None, 'methods': ['trajectory_based'],
                   'initial_labeled_size': .6,
                   'test_size': .2,
                   'label_free': True,
                   })

    if config_override is not None:
        config.update(config_override)
    model, X_train, y_train, X_cal, y_cal, X_test, y_test = init_experiment(config)

    results = []
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=100, callbacks=[log_callback])

    # Print the best parameters
    print('Best trial:')
    trial = study.best_trial

    print(f'Spearman: {trial.value}')
    print('Best hyperparameters:')
    for key, value in trial.params.items():
      print(f'  {key}: {value}')

    df = pd.DataFrame(results)
    df.to_csv(f'{config['results_dir']}/{config['dataset']}/hyper_params_difficulty.optuna.csv', index=False)

    return trial


# ------------------------------------------------------------------ #
# Example usage and evaluation against absolute error of a reference model
# ------------------------------------------------------------------ #
# if __name__ == "__main__":
  # toy demo -------------------------------------------------------
  # for dataset in ['bike_sharing_daily', 'california_housing', 'complex', 'ct_slice', 'diabetes', 'protein_tertiary', 'superconductivity', 'synthetic', 'wine_quality', 'year_prediction_msd']:
  #     compare_difficulty_scores(dataset)

  # print('Done :]')

