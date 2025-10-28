import pickle
from pathlib import Path
import numpy as np
import xgboost as xgb
from scipy.stats import median_abs_deviation, pearsonr, spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV
from statsmodels.distributions.empirical_distribution import ECDF
from xgboost import XGBModel


# ------------------------------------------------------------
# Utilities for aligned trajectories and adaptive δ
# ------------------------------------------------------------

def align_margins_to_labels(m: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Align margins so the correct direction is positive.
    Args:
        m: margin trajectories, shape [n, R]
        y: binary labels in {0,1}, shape [n]
    Returns:
        m_aligned: shape [n, R]
    """
    y_sign = 2 * y.reshape(-1, 1) - 1  # {−1, +1}
    return m * y_sign


def increments_from_margins(m_aligned: np.ndarray) -> np.ndarray:
    """Compute Δm per boosting round (same length as m)."""
    return np.diff(m_aligned, axis=1, prepend=m_aligned[:, :1])


def delta_from_increments_global(d_m: np.ndarray, factor: float = 1.5) -> float:
    """Global δ shared by all samples: δ = factor * MAD(|Δm|)."""
    A = np.abs(d_m)
    mad = median_abs_deviation(A, axis=None, scale=1.0)
    mad = float(mad) if mad is not None else 0.0
    return float(factor * (mad + 1e-12))


def delta_from_increments_per_sample(d_m: np.ndarray, factor: float = 1.5) -> np.ndarray:
    """Per-sample δ_i = factor * MAD_i(|Δm_i|)."""
    A = np.abs(d_m)
    return factor * median_abs_deviation(A, axis=1, scale=1.0)  # shape [n]

class TrajectoryRanker:
  def __init__(self, base_model: XGBModel, config):
    self.config = config
    self.base_model = base_model
    self.ranking_model = None
    self.ranking_ecdf = None
    self.ranking_calibrator = None
    self.ranking_model_file = f"Models/{self.config['dataset']}/trajectory_ranker.pkl"
    self.calibrator_file = f"Models/{self.config['dataset']}/trajectory_calibrator.pkl"
    self.ecdf_file = f"Models/{self.config['dataset']}/trajectory_ecdf.pkl"
    self.load_ranking_model()


  def get_num_trees(self):
    n_rounds = getattr(self.base_model, 'n_estimators', None)
    if n_rounds is None:
      n_rounds = self.base_model.num_boosted_rounds()
    n_rounds = int(n_rounds)
    return n_rounds

  def _compress_traj(self, traj: np.ndarray) -> np.ndarray:
      """
      Optionally compress a long trajectory by block-averaging to a target
      number of steps (config['compress_to']). When disabled or T <= target,
      returns traj unchanged.
      """

      trim = int(self.config.get('trim_to', 300))
      traj = traj[:, :min(trim, traj.shape[1])]

      target = int(self.config.get('compress_to', 300))
      n, T = traj.shape
      if target <= 0 or T <= target:
          return traj

      B = int(np.ceil(T / target))              # block size
      pad = (B - (T % B)) % B                   # pad to multiple of B
      if pad:
          pad_vals = np.repeat(traj[:, -1:], pad, axis=1)
          traj = np.concatenate([traj, pad_vals], axis=1)

      Tnew = traj.shape[1] // B
      # block-mean over size-B chunks
      traj_c = traj.reshape(n, Tnew, B).mean(axis=2)
      return traj_c

  def _best_mid_slice(self, traj: np.ndarray, head_size: int, tail_size: int) -> tuple[int, int]:
      """
      Choose the highest-activity contiguous 'mid' window using a sliding
      sum over median |Δ| across samples. Length is config['mid_size_frac']*T
      (clipped to [mid_min, mid_max]).
      Returns (start, length). If no room, returns (head_size, max(0, T-head_size-tail_size)).
      """
      n, T = traj.shape
      if T - head_size - tail_size <= 5:
          return head_size, max(0, T - head_size - tail_size)

      # per-round activity
      d = np.diff(traj, axis=1, prepend=traj[:, :1])
      e = np.median(np.abs(d), axis=0)

      # smooth a bit
      k = int(self.config.get('mid_smooth_k', 7))
      if k > 1:
          w = np.ones(k) / k
          e = np.convolve(e, w, mode='same')

      # desired mid length
      mid_frac = float(self.config.get('mid_size_frac', 0.15))
      mid_min  = int(self.config.get('mid_min', 20))
      mid_maxf = float(self.config.get('mid_max_frac', 0.25))
      L = int(np.clip(round(mid_frac * T), mid_min, max(mid_min, int(mid_maxf * T))))
      L = min(L, T - head_size - tail_size)

      if L <= 0:
          return head_size, 0

      # sliding window sum of e to pick the most active block
      win = np.ones(L)
      s = np.convolve(e, win, mode='valid')
      # constrain mid to lie between head and tail
      lo = head_size
      hi = T - tail_size - L
      if hi < lo:
          return head_size, max(0, T - head_size - tail_size)

      start_candidates = np.arange(len(s))
      mask = (start_candidates >= lo) & (start_candidates <= hi)
      start = int(start_candidates[mask][np.argmax(s[mask])]) if mask.any() else head_size
      return start, L

  def extract_features(self, traj, delta=None):
    if delta is None:
        delta = self.config['delta']

    # --- Compress long trajectories before feature extraction ---
    traj = self._compress_traj(traj)

    n, T = traj.shape

    # keep your fractions; no caps
    head_frac = float(self.config.get('head_size', 0.3))
    tail_frac = float(self.config.get('tail_size', 0.2))
    head_size = max(5, int(round(head_frac * T)))
    tail_size = max(5, int(round(tail_frac * T)))

    abs_traj = np.abs(traj)

    # ---------- global features ----------
    f_std   = traj.std(axis=1)
    f_mad   = median_abs_deviation(traj, axis=1)
    f_peak  = abs_traj.max(axis=1)
    f_area  = (abs_traj > delta).sum(axis=1)
    f_auc   = abs_traj.sum(axis=1)

    # longest same-sign run
    signs = np.sign(traj)
    f_long = []
    for i in range(n):
        flips = np.concatenate(([0], signs[i,1:] != signs[i,:-1], [True]))
        runs  = np.diff(np.where(flips)[0])
        f_long.append(runs.max() if runs.size else 0)
    f_long = np.array(f_long)

    # ---------- head / tail ----------
    head = traj[:, :head_size]
    tail = traj[:, -tail_size:]
    abs_head = np.abs(head)
    abs_tail = np.abs(tail)

    f_head_auc   = abs_head.sum(axis=1)
    f_head_std   = head.std(axis=1)
    f_head_peak  = abs_head.max(axis=1)
    f_head_area  = (abs_head > delta).sum(axis=1)

    f_t_auc  = abs_tail.sum(axis=1)
    f_t_std  = tail.std(axis=1)
    f_t_peak = abs_tail.max(axis=1)

    # slope over head
    t = np.arange(head_size)
    f_head_slope = np.array([np.polyfit(t, head[i], 1)[0] for i in range(n)])

    tail_head_ratio = f_t_auc / (f_head_auc + 1e-6)

    # ---------- mid-window chosen by activity ----------
    mid_start, mid_len = self._best_mid_slice(traj, head_size, tail_size)
    if mid_len > 0:
        mid = traj[:, mid_start: mid_start + mid_len]
        abs_mid = np.abs(mid)
        f_mid_auc   = abs_mid.sum(axis=1)
        f_mid_std   = mid.std(axis=1)
        f_mid_peak  = abs_mid.max(axis=1)
        f_mid_area  = (abs_mid > delta).sum(axis=1)
    else:
        # zeros if no room
        f_mid_auc = np.zeros(n); f_mid_std = np.zeros(n)
        f_mid_peak = np.zeros(n); f_mid_area = np.zeros(n)

    # ---------- exponential-weighted features over full series ----------
    hl_frac = float(self.config.get('ew_halflife_frac', 0.10))  # halflife as fraction of T
    halflife = max(1, int(round(hl_frac * T)))
    w = np.exp(-np.log(2) * np.arange(T) / halflife).reshape(1, -1)
    w = w / (w.sum(axis=1, keepdims=True) + 1e-12)
    mu_w = (w * traj).sum(axis=1, keepdims=True)
    f_ew_auc = (w * abs_traj).sum(axis=1)
    f_ew_std = np.sqrt((w * (traj - mu_w) ** 2).sum(axis=1))

    # invert so higher=harder
    return {
        'std_inv'         : -f_std,
        'mad_inv'         : -f_mad,
        'peak_inv'        : -f_peak,
        'area_inv'        : -f_area,
        'auc_inv'         : -f_auc,
        'longrun_inv'     : -f_long,

        'head_auc_inv'    : -f_head_auc,
        'head_std_inv'    : -f_head_std,
        'head_peak_inv'   : -f_head_peak,
        'head_area_inv'   : -f_head_area,
        'head_slope_inv'  : -f_head_slope,

        'tail_auc_inv'    : -f_t_auc,
        'tail_std_inv'    : -f_t_std,
        'tail_peak_inv'   : -f_t_peak,
        'tail_head_ratio' :  tail_head_ratio,

        'mid_auc_inv'     : -f_mid_auc,
        'mid_std_inv'     : -f_mid_std,
        'mid_peak_inv'    : -f_mid_peak,
        'mid_area_inv'    : -f_mid_area,

        'ew_auc_inv'      : -f_ew_auc,
        'ew_std_inv'      : -f_ew_std,
    }

  def train_trajectory_ranks(self, X, y, X_calib, y_calib, save=False):
    X_features, feature_names = self.gen_trajectory_features(X, y)

    errors = self.get_errors(X, y)

    ranking_model_size = self.config.get('ranking_model_size', 100)
    self.ranking_model = GradientBoostingRegressor(n_estimators=ranking_model_size, max_depth=3, learning_rate=0.03, min_samples_leaf=3, min_samples_split=2, subsample=.8, random_state=0).fit(X_features, errors)

    # Fit ECDF to the predicted scores
    calib_scores = self.predict(X_calib, y_calib)
    self.ranking_ecdf = ECDF(calib_scores)

    if save:
      with open(self.ranking_model_file, 'wb') as f:
        pickle.dump(self.ranking_model, f)
      with open(self.ecdf_file, 'wb') as f:
        pickle.dump(self.ranking_ecdf, f)

  def load_ranking_model(self):
    if Path(self.ranking_model_file).is_file():
      with open(self.ranking_model_file, 'rb') as f:
        self.ranking_model = pickle.load(f)
      with open(self.ecdf_file, 'rb') as f:
        self.ranking_ecdf = pickle.load(f)

  def predict(self, X, y_true=None):   # added y for compatibility with SampleDifficultyMeasures
    X_features, _ = self.gen_trajectory_features(X, y_true)
    y_pred = self.ranking_model.predict(X_features)
    if self.ranking_ecdf is not None:
      y_pred = self.ranking_ecdf(y_pred)
    return y_pred

  def eval_trajectory_ranks(self, X, y_true, errors, feature_names, full=False):
    y_pred = self.predict(X, y_true)

    r, _   = pearsonr(y_pred, errors)
    rho,_  = spearmanr(y_pred, errors)
    print(f'Pearson r={r:.3f}  |  Spearman ρ={rho:.3f}')

  def get_errors(self, X, y):
    raise NotImplementedError

  def gen_trajectory_features(self, X, y):
    raise NotImplementedError


class TrajectoryRankerBinaryClassification(TrajectoryRanker):
  def __init__(self, base_model, calibrate, config):
    super().__init__(base_model, config)
    self.calibrate = calibrate

  def compute_margin_traj_binary(self, X):
      dm = xgb.DMatrix(X)
      R = self.get_num_trees()
      margins = [self.base_model.get_booster().predict(dm, output_margin=True, iteration_range=(0, r)) for r in range(1, R+1)]
      return np.stack(margins, axis=1)                # shape: [n, R]

  def extract_features(self, traj, delta=None):
    f = super().extract_features(traj)
    # number of sign flips
    f_switches = np.sum(np.sign(traj[:, 1:] * traj[:, :-1]) == -1, axis=1)
    f['switches'] = f_switches

    return f

    # --- public API: generate features from trend & oscillation trajectories ---
  def gen_trajectory_features(self, X, y_true=None):
      """Return features built from two aligned trajectories:
      - trend_traj_aligned: cumulative margins aligned to true / predicted label (m_aligned)
      - osc_traj_aligned  : increments Δm of the aligned margins (d_m)
      δ for oscillations is chosen adaptively: δ = factor * MAD(|Δm|).
      δ for trend uses the same rule unless overridden via config['delta_trend'].
      """
      # Trend trajectory = cumulative margins, aligned
      trend_traj = self.compute_margin_traj_binary(X)

      label_free = bool(self.config.get('label_free', False) or (y_true is None))
      strategy = str(self.config.get('label_free_strategy', 'predicted')).lower()

      if not label_free:
          # align to true label
          trend_traj_aligned = align_margins_to_labels(trend_traj, y_true)
          osc_traj_aligned = increments_from_margins(trend_traj_aligned)
      else:
          if strategy == 'predicted':
              # align to predicted class (no access to true labels)
              proba = self.base_model.predict_proba(X)
              yhat = (proba[:, 1] >= 0.5).astype(int)
              trend_traj_aligned = align_margins_to_labels(trend_traj, yhat)
              osc_traj_aligned = increments_from_margins(trend_traj_aligned)
          elif strategy == 'magnitude':
              # purely sign-invariant features
              trend_traj_aligned = np.abs(trend_traj)
              # oscillations from raw margins but take absolute increments
              osc_traj_aligned = np.abs(np.diff(trend_traj, axis=1, prepend=trend_traj[:, :1]))
          else:
              raise ValueError("label_free_strategy must be 'predicted' or 'magnitude'")

      # Choose δ
      factor = self.config.get('delta_factor', 1.5)
      delta_mode = self.config.get('delta_mode', 'per_sample')  # 'per_sample' or 'global'
      if delta_mode == 'per_sample':
          delta_osc = delta_from_increments_per_sample(osc_traj_aligned, factor=factor)
      else:
          delta_osc = delta_from_increments_global(osc_traj_aligned, factor=factor)

      # trend δ (optional override)
      delta_trend = self.config.get('delta_trend', None)
      if delta_trend is None:
          # Use same robust rule on |m| as a reasonable default
          delta_trend = float(factor * median_abs_deviation(np.abs(trend_traj_aligned), axis=None, scale=1.0))

      # Extract features (trend vs oscillation)
      head_size = self.config['head_size']
      self.config['head_size'] = self.config['head_size_margin']
      trend_feats = self.extract_features(trend_traj_aligned, delta=delta_trend)
      self.config['head_size'] = head_size
      osc_feats   = self.extract_features(osc_traj_aligned,   delta=delta_osc)

      # Prefix keys and combine
      features = {}
      for k, v in trend_feats.items():
          features[f'trend_{k}'] = v
      for k, v in osc_feats.items():
          features[f'osc_{k}'] = v

      # To matrix
      feature_names = sorted(features)
      X_features = np.vstack([features[name] for name in feature_names]).T
      return X_features, feature_names

  def get_errors(self, X, y_true):
    probas     = self.base_model.predict_proba(X)[:, 1]
    y_pred_cal = self.calibrate(probas)

    errors = (y_true - y_pred_cal) ** 2

    return errors

class TrajectoryRankerRegression(TrajectoryRanker):
  def compute_raw_traj(self, X):
    # Compute predictions at each stage
    dm = xgb.DMatrix(X, enable_categorical=True)
    T  = self.get_num_trees()
    return np.stack([
      self.base_model.get_booster().predict(dm, output_margin=True, iteration_range=(t, t+1)).ravel()
      for t in range(T)
    ], axis=1)

  def compute_residual_traj(self, X, y_true):
      pred_traj = self.compute_raw_traj(X)

      # Convert to residual trajectory: y_true - y_pred
      y_true_expanded = y_true.reshape(-1, 1)  # Shape: (n_samples, 1)
      residual_traj = y_true_expanded - pred_traj  # Broadcasting to (n_samples, T)

      return residual_traj

  def gen_trajectory_features(self, X, y_true=None):
    if self.config.get('label_free', False):
      y_true = None

    # 1. Compute both trajectories
    raw_traj  = self.compute_raw_traj(X)

    # 2. Extract both feature sets
    raw_feats  = self.extract_features(raw_traj)
    if y_true is not None:
        residual_traj = self.compute_residual_traj(X, y_true)
        residual_feats = self.extract_features(residual_traj)
    else:
        residual_feats = None
        # Fallback: use scaled raw trajectory if y_true unavailable
        # scaled_traj = raw_traj / (np.std(raw_traj, axis=1, keepdims=True) + 1e-6)
        # residual_feats = self.extract_features(scaled_traj)

    # 3. Prefix keys and combine
    features = {}
    for k,v in raw_feats.items():
      features[f'raw_{k}'] = v
    if y_true is not None:
      for k,v in residual_feats.items():
        features[f'res_{k}'] = v

    # 4. Build design matrix
    feature_names = sorted(features.keys())
    X_features = np.vstack([features[f] for f in feature_names]).T

    return X_features, feature_names

  def get_errors(self, X, y_true):
    y_pred = self.base_model.predict(X)
    errors = (y_true - y_pred) ** 2  # Squared error for regression

    return errors
