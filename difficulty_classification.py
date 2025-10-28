from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import seaborn as sns

from trajectory import TrajectoryRanker, TrajectoryRankerBinaryClassification


class SampleDifficultyMeasures:
  """Implementation of various sample difficulty measures"""

  @staticmethod
  def k_disagreeing_neighbors(X, y, k=5):
    """K-Disagreeing Neighbors (KDN) difficulty measure"""
    nn = NearestNeighbors(n_neighbors=k+1)
    nn.fit(X)

    distances, indices = nn.kneighbors(X)

    difficulty_scores = np.zeros(len(y))
    for i in range(len(y)):
      neighbor_indices = indices[i, 1:]  # Exclude self
      neighbor_labels = y[neighbor_indices]
      disagreements = sum(neighbor_labels != y[i])
      difficulty_scores[i] = disagreements / k

    return difficulty_scores

  @staticmethod
  def class_overlap(X, y, n_estimators=100):
    """Class Overlap measure using Random Forests margins"""
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    rf.fit(X, y)

    probs = rf.predict_proba(X)

    margins = np.zeros(len(y))
    for i in range(len(y)):
      sorted_probs = np.sort(probs[i])
      margins[i] = sorted_probs[-1] - sorted_probs[-2] if len(sorted_probs) > 1 else sorted_probs[0]

    # Invert so higher values mean higher difficulty
    return 1 - margins

  @staticmethod
  def dynamic_instance_hardness(X, y, estimator=None, cv=5):
    """
    Dynamic Instance Hardness (DIH):
    Returns for each sample 1 - P(true class) where probabilities are estimated
    via out-of-fold predictions in cross-validation.
    """
    if estimator is None:
        estimator = RandomForestClassifier()
    # get out-of-fold predicted probabilities
    proba = cross_val_predict(estimator, X, y, cv=cv, method='predict_proba')
    # probability of the true class for each sample
    true_proba = proba[np.arange(len(y)), y]
    return 1.0 - true_proba

  @staticmethod
  def dynamic_instance_hardness_perplexity(X_train, y_train, n_rounds=10, gamma=0.9):
    """Dynamic Instance Hardness (DIH) based on XGBoost"""
    n_classes = len(np.unique(y_train))

    params = {
      'learning_rate': 0.1,
      'max_depth': 6,
      'min_child_weight': 1,
      'subsample': 0.8,
      'colsample_bytree': 0.8,
      'random_state': 42
    }

    if n_classes == 2:
      params['objective'] = 'binary:logistic'
    else:
      params['objective'] = 'multi:softprob'
      params['num_class'] = n_classes

    train_dih = np.zeros(X_train.shape[0])

    for i in range(n_rounds):
      model = xgb.XGBClassifier(**params)
      model.fit(X_train, y_train)

      if n_classes == 2:
        train_preds = model.predict(X_train)
      else:
        train_preds = np.argmax(model.predict_proba(X_train), axis=1)

      train_inst_hardness = (train_preds != y_train).astype(float)

      if i == 0:
        train_dih = train_inst_hardness
      else:
        train_dih = gamma * train_inst_hardness + (1 - gamma) * train_dih

    return train_dih

class DifficultyAnalyzer:
  """Class for analyzing and comparing difficulty measures"""
  hard_w = 2.5
  hard_q = 80

  @staticmethod
  def compare_baseline_measures(X_train, y_train, n_rounds=10):
    """Compare different difficulty measures on the same dataset"""
    print("Computing difficulty measures...")

    # Compute different difficulty measures
    kdn_scores = SampleDifficultyMeasures.k_disagreeing_neighbors(X_train, y_train, k=5)
    overlap_scores = SampleDifficultyMeasures.class_overlap(X_train, y_train, n_estimators=10)
    dih_scores = SampleDifficultyMeasures.dynamic_instance_hardness(X_train, y_train, n_rounds=n_rounds)

    # Create DataFrame
    scores_df = pd.DataFrame({
      'KDN': kdn_scores,
      'ClassOverlap': overlap_scores,
      'DIH': dih_scores,
      'Target': y_train
    })

    # Compute correlations
    corr = scores_df[['KDN', 'ClassOverlap', 'DIH']].corr()
    print("\nCorrelation between difficulty measures:")
    print(corr)

    return scores_df

  @staticmethod
  def visualize_results(scores_df):
    """Create visualizations for difficulty measure analysis"""
    # Correlation heatmap
    corr = scores_df[['KDN', 'ClassOverlap', 'DIH']].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Correlation Between Difficulty Measures')
    plt.tight_layout()
    plt.show()

    # Distribution plots
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    sns.histplot(scores_df['KDN'], kde=True)
    plt.title('K-Disagreeing Neighbors')

    plt.subplot(1, 3, 2)
    sns.histplot(scores_df['ClassOverlap'], kde=True)
    plt.title('Class Overlap')

    plt.subplot(1, 3, 3)
    sns.histplot(scores_df['DIH'], kde=True)
    plt.title('Dynamic Instance Hardness')

    plt.tight_layout()
    plt.show()

    # Box plots by class
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    sns.boxplot(x='Target', y='KDN', data=scores_df)
    plt.title('KDN by Class')

    plt.subplot(1, 3, 2)
    sns.boxplot(x='Target', y='ClassOverlap', data=scores_df)
    plt.title('Class Overlap by Class')

    plt.subplot(1, 3, 3)
    sns.boxplot(x='Target', y='DIH', data=scores_df)
    plt.title('DIH by Class')

    plt.tight_layout()
    plt.show()

  @staticmethod
  def plot_trajectories(traj, scores, title, num_traj=5):
    # ---- ASSUMING YOU HAVE ----
    # traj: np.ndarray of shape (n_samples, n_rounds)
    # kdn_scores: np.ndarray of shape (n_samples,)

    # 1. Find indices of the lowest and highest scores
    sorted_idx = np.argsort(scores)

    outlier = len(scores) // 100
    low_idx  = sorted_idx[outlier:outlier+num_traj]
    high_idx = sorted_idx[-outlier-num_traj:-outlier]

    n_rounds = traj.shape[1]
    x = np.arange(n_rounds)

    # 2. Pick two distinct colormaps for the two groups
    colors_low  = plt.cm.viridis(np.linspace(0, 1, len(low_idx)))
    colors_high = plt.cm.plasma(np.linspace(0, 1, len(high_idx)))

    # 3. Plot
    plt.figure(figsize=(10, 6))
    for i, idx in enumerate(low_idx):
      plt.plot(x, traj[low_idx[i]],
               label=f'Easy #{i+1} err={scores[low_idx[i]]:.4f}',
               color='g')
      plt.plot(x, traj[high_idx[i]],
               label=f'Weak #{i+1}, err={scores[high_idx[i]]:.4f}',
               color='r')
      plt.xlabel('Tree (Boosting Round) Index')
      # plt.ylabel('Tree Contribution (Log-Odds)')
      plt.title(title)
      plt.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
      plt.tight_layout()
      plt.show()

  @staticmethod
  def weights_by_score(scores, n, q=80, hard_w: float = 2):
    cutoff  = np.percentile(scores, q)
    hard  = scores >= cutoff
    w     = np.ones(n)
    w[hard] = hard_w   # <-- weight factor; adjust as you like

    return w          # 1 for easy and hard_w for hard samples
    # return scores       # use score as weight assuming ascending order by difficulty

  @staticmethod
  def compare_measures(trajectory_ranker: TrajectoryRankerBinaryClassification, X, y):
    errors     = trajectory_ranker.get_errors(X, y)

    kdn_scores = SampleDifficultyMeasures.k_disagreeing_neighbors(X, y, k=5)
    dih_scores = SampleDifficultyMeasures.dynamic_instance_hardness(X, y)
    co_scores = SampleDifficultyMeasures.class_overlap(X, y)
    traj_scores = trajectory_ranker.predict(X, y)

    methods = [('trajectory', traj_scores), ('kdn', kdn_scores), ('dih', dih_scores), ('class overlap', co_scores)]

    dffile = 'Results/Classification/Experiments.Measure.csv'
    if Path(dffile).exists():
      dfr = pd.read_csv(dffile)
    else:
      dfr = pd.DataFrame(columns=['name', 'method', 'pearsonr', 'spearmanr'])

    results = {}
    for method, scores in methods:
      df = dfr[(dfr.name == trajectory_ranker.config['dataset']) & (dfr.method == method)]
      if len(df) > 0:
        results[method] = {'pearsonr': df.iloc[0]['pearsonr'], 'spearmanr': df.iloc[0]['spearmanr']}
        continue

      p, _   = pearsonr(scores, errors)
      s,_  = spearmanr(scores, errors)
      df = pd.DataFrame({'name': [trajectory_ranker.config['dataset']], 'method': [method], 'pearsonr': [p], 'spearmanr': [s]})
      dfr = pd.concat([dfr, df], ignore_index=True)
      dfr.to_csv(dffile, index=False)
      results[method] = {'pearsonr': p, 'spearmanr': s}

    for method, res in results.items():
      print(f"\nResults for {method.upper()}:")
      print(f"  pearsonr: {res['pearsonr']:.4f}")
      print(f"  spearmanr : {res['spearmanr']:.4f}")
      # print("  Classification report:")
      # print(res['report'])

    print("\n--- Done ---")
    return results

  @staticmethod
  def compare_finetune(trajectory_ranker: TrajectoryRanker):
    experiment_file = 'Results/Experiments.FineTune.csv'
    if Path(experiment_file).exists():
      dfr = pd.read_csv(experiment_file)
    else:
      dfr = pd.DataFrame(columns=['name', 'method', 'hard_w', 'accuracy', 'roc_auc'])

    # Add base performance
    df = dfr[(dfr.name == trajectory_ranker.xgb_trainer.data_loader.name) & (dfr.method == 'base')]
    if len(df) == 0:
      _, acc, roc_auc, _ = trajectory_ranker.xgb_trainer.eval(trajectory_ranker.xgb_trainer.model, trajectory_ranker.xgb_trainer.data_loader.X_test, trajectory_ranker.xgb_trainer.data_loader.y_test, verbose=False)
      df = pd.DataFrame({'name': [trajectory_ranker.xgb_trainer.data_loader.name], 'method': ['base'], 'hard_w': [0], 'accuracy': [acc], 'roc_auc': [roc_auc]})
      dfr = pd.concat([dfr, df], ignore_index=True)

    X = trajectory_ranker.xgb_trainer.data_loader.X_score
    y = trajectory_ranker.xgb_trainer.data_loader.y_score
    n = X.shape[0]

    results = {}
    methods = [('trajectory', trajectory_ranker.predict), 
               ('naive', lambda X, y: np.random.permutation(n)),
               ('kdn', SampleDifficultyMeasures.k_disagreeing_neighbors),
               ('dih', SampleDifficultyMeasures.dynamic_instance_hardness),
               ('class overlap', SampleDifficultyMeasures.class_overlap)]

    for method, f in methods:
      df = dfr[(dfr.name == trajectory_ranker.xgb_trainer.data_loader.name) & (dfr.method == method) & (dfr.hard_w == DifficultyAnalyzer.hard_w)]
      if len(df) > 0:
        results[method] = {'accuracy': df.iloc[0]['accuracy'], 'roc_auc': df.iloc[0]['roc_auc']}
        continue
      scores = f(X, y)
      weights = DifficultyAnalyzer.weights_by_score(scores, n, q=DifficultyAnalyzer.hard_q, hard_w=DifficultyAnalyzer.hard_w)
      xgb_trainer = XGBoostTrainer(trajectory_ranker.xgb_trainer.data_loader)
      ret = xgb_trainer.fine_tune(X, y, weight=weights)
      df = pd.DataFrame({'name': [trajectory_ranker.xgb_trainer.data_loader.name], 'method': [method], 'hard_w':[ DifficultyAnalyzer.hard_w], 'accuracy': [ret['accuracy']], 'roc_auc': [ret['roc_auc']]})
      dfr = pd.concat([dfr, df], ignore_index=True)
      dfr.to_csv(experiment_file, index=False)
      results[method] = {'accuracy': ret['accuracy'], 'roc_auc': ret['roc_auc']}

    # --- 5) Print a tidy summary ---
    for method, res in results.items():
      print(f"\nResults for {method.upper()}:")
      print(f"  Accuracy: {res['accuracy']:.4f}")
      print(f"  ROC-AUC : {res['roc_auc']:.4f}")
      # print("  Classification report:")
      # print(res['report'])

    print("\n--- Done ---")

    return results

  @staticmethod
  def compare_iterative_finetune(trajectory_ranker: TrajectoryRanker, num_iters=10):
    experiment_file = 'Results/Experiments.FineTune.Iterative.csv'
    if Path(experiment_file).exists():
      dfr = pd.read_csv(experiment_file)
    else:
      dfr = pd.DataFrame(columns=['name', 'method', 'iter', 'accuracy', 'roc_auc'])

    X = trajectory_ranker.xgb_trainer.data_loader.X_score
    y = trajectory_ranker.xgb_trainer.data_loader.y_score
    n = X.shape[0]

    results = {}
    methods = [('trajectory', trajectory_ranker.predict),
               ('naive', lambda X, y: np.random.permutation(n)),
               ('kdn', SampleDifficultyMeasures.k_disagreeing_neighbors),
               ('dih', SampleDifficultyMeasures.dynamic_instance_hardness),
               ('class overlap', SampleDifficultyMeasures.class_overlap)]

    for method, f in methods:
      print(f"Iterative fine-tuning for {method}...")
      df = dfr[(dfr.name == trajectory_ranker.xgb_trainer.data_loader.name) & (dfr.method == method) & (dfr.iter == num_iters)]
      if len(df) > 0:
        results[method] = {'accuracy': df.iloc[0]['accuracy'], 'roc_auc': df.iloc[0]['roc_auc']}
        continue

      xgb_trainer = XGBoostTrainer(trajectory_ranker.xgb_trainer.data_loader)
      for it in range(num_iters):
        scores = f(X, y)
        # c) select hardest samples
        n_select = int(len(X) * (100-DifficultyAnalyzer.hard_q) / 100)
        hardest_idx = np.argsort(scores)[-n_select:]
        X_hard = X[hardest_idx]
        y_hard = y[hardest_idx]
        ret = xgb_trainer.fine_tune(X_hard, y_hard, weight=None, num_rounds=10)
        print(f'Iter {it+1}: Accuracy: {ret['accuracy']:.4f}, ROC-AUC: {ret['roc_auc']:.4f}')
        if method == 'trajectory':
          trajectory_ranker.base_model = xgb_trainer.model

      df = pd.DataFrame({'name': [trajectory_ranker.xgb_trainer.data_loader.name], 'method': [method], 'iter':[num_iters], 'accuracy': [ret['accuracy']], 'roc_auc': [ret['roc_auc']]})
      dfr = pd.concat([dfr, df], ignore_index=True)
      dfr.to_csv(experiment_file, index=False)

      results[method] = {'accuracy': ret['accuracy'], 'roc_auc': ret['roc_auc']}

    # --- 5) Print a tidy summary ---
    for method, res in results.items():
      print(f"\nResults for {method.upper()}:")
      print(f"  Accuracy: {res['accuracy']:.4f}")
      print(f"  ROC-AUC : {res['roc_auc']:.4f}")
      # print("  Classification report:")
      # print(res['report'])

    print("\n--- Done ---")

    return results
