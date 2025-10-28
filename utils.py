"""
Utility Functions for Active Learning Framework - Regression

Common utilities for logging, data validation, result saving, and
general helper functions used across the regression framework.
"""

import numpy as np
import pandas as pd
import logging
import os
from typing import Dict, Any, Optional
from datetime import datetime
import json

from active_learning_framework import ActiveLearningFrameworkRegression, ActiveLearningFrameworkClassification
from data_loader import DatasetLoaderRegression, DatasetLoaderClassification
from trajectory import TrajectoryRankerRegression, TrajectoryRankerBinaryClassification


def setup_logging(name='active_learning', level: str = 'INFO', log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup logging configuration for the framework.

    Args:
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        log_file: Optional log file path for file output

    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    logger.handlers = []

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

def save_results(comparison_df: pd.DataFrame,
                summary_stats: Dict[str, Any],
                learning_curves: Any,
                config: Dict[str, Any],
                results_dir: str = 'Results/Regression') -> str:
    """
    Save all experimental results to files.

    Args:
        comparison_df: DataFrame with method comparison results
        summary_stats: Dictionary with summary statistics
        learning_curves: Matplotlib figure with learning curves
        config: Experimental configuration
        results_dir: Directory to save results

    Returns:
        Path to results directory
    """
    logger = logging.getLogger('active_learning')

    # Create results directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_results_dir = os.path.join(results_dir, config['dataset'], f"experiment_{timestamp}")
    os.makedirs(full_results_dir, exist_ok=True)

    # Save comparison results
    comparison_path = os.path.join(full_results_dir, "active_learning_results.csv")
    comparison_df.to_csv(comparison_path, index=False)

    # Save summary statistics
    stats_path = os.path.join(full_results_dir, "active_learning_summary.csv")
    stats_df = pd.DataFrame([summary_stats])
    stats_df.to_csv(stats_path, index=False)

    # Save learning curves
    curves_path = os.path.join(full_results_dir, "active_learning_curves.png")
    if learning_curves is not None:
        try:
            learning_curves.suptitle(f"Active Learning Methods Comparison - {config['dataset']}", fontsize=16, fontweight='bold')
            learning_curves.tight_layout()                       # let Matplotlib adjust spacing
            learning_curves.subplots_adjust(top=0.92)            # keep room for the suptitle
            learning_curves.savefig(curves_path, dpi=300)
        except Exception as e:
            logger.warning(f"Save curves figure failed with error: {e}. Using random selection.")

    # Save configuration
    config_path = os.path.join(full_results_dir, "experiment_config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2, default=str)

    # Create symlinks to latest results (for convenience)
    latest_dir = os.path.join(results_dir, "latest")
    if os.path.exists(latest_dir):
        if os.path.islink(latest_dir):
            os.unlink(latest_dir)

    if os.name != 'nt':  # Unix-like systems
        if os.path.lexists(latest_dir):
            os.unlink(latest_dir)  # removes files and symlinks (even broken ones)
        os.symlink(full_results_dir, latest_dir)

    logging.info(f"Results saved to: {full_results_dir}")
    return full_results_dir

def ensure_reproducibility(seed: int = 42) -> None:
    """
    Set random seeds for reproducible results.

    Args:
        seed: Random seed value
    """
    np.random.seed(seed)

    try:
        import random
        random.seed(seed)
    except ImportError:
        pass

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
    except ImportError:
        pass

def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and fill in default configuration values for regression.

    Args:
        config: Configuration dictionary

    Returns:
        Validated configuration with defaults
    """
    defaults = {
        'n_samples': 2000,
        'n_features': 20,
        'n_informative': 15,
        'n_targets': 1,
        'noise': 0.1,
        'random_state': 42,
        'test_size': 0.3,
        'initial_labeled_size': 0.2,
        'n_iterations': 5,
        'batch_size': 50,
        'results_dir': 'Results/Regression'
    }

    # Fill in missing values
    for key, default_value in defaults.items():
        if key not in config:
            config[key] = default_value

    # Validate ranges
    assert 0 < config['test_size'] < 1, "test_size must be between 0 and 1"
    assert 0 < config['initial_labeled_size'] < 1, "initial_labeled_size must be between 0 and 1"
    assert config['n_iterations'] > 0, "n_iterations must be positive"
    assert config['batch_size'] > 0, "batch_size must be positive"
    assert config['noise'] >= 0, "noise must be non-negative"

    return config

def gen_all_for_dataset(dataset, task, config=None):
    if config is None:
        config = json.load(open(f'config_example_{task}.json'))
    if task == 'regression':
        dataset_loader_class = DatasetLoaderRegression
        al_class = ActiveLearningFrameworkRegression
    elif task == 'classification':
        config['n_features'] = 20
        dataset_loader_class = DatasetLoaderClassification
        al_class = ActiveLearningFrameworkClassification
    else:
        raise ValueError(f"Invalid task: {task}")

    config['dataset'] = dataset

    dataset_loader = dataset_loader_class(config)
    X_train, X_test, y_train, y_test, X_cal, y_cal = dataset_loader.load_benchmark_dataset()
    framework = al_class(
        initial_X=X_train,
        initial_y=y_train,
        pool_X=X_cal,
        pool_y=y_cal,
        test_X=X_test,
        test_y=y_test,
        config=config,
    )

    ret = {
        'X_train': X_train,
        'y_train': y_train,
        'X_cal': X_cal,
        'y_cal': y_cal,
        'X_test': X_test,
        'y_test': y_test,
    }

    if task == 'regression':
        model = framework._train_model(X_train, y_train)
        y_hat_train = model.predict(X_train)
        y_hat_cal = model.predict(X_cal)
        y_hat_test = model.predict(X_test)
        ret |= {
            'y_hat_train': y_hat_train,
            'y_hat_cal': y_hat_cal,
            'y_hat_test': y_hat_test
        }
        trajectory_ranker = TrajectoryRankerRegression(model, config=config)
    elif task == 'classification':
        model, calibrate = framework._train_model(X_train, y_train)
        proba_train = model.predict_proba(X_train)
        proba_cal = model.predict_proba(X_cal)
        proba_test = model.predict_proba(X_test)
        ret |= {
        'proba_train': proba_train,
        'proba_cal': proba_cal,
        'proba_test': proba_test,
        }
        trajectory_ranker = TrajectoryRankerBinaryClassification(model, calibrate, config=config)
    else:
        raise ValueError(f"Invalid task: {task}")

    trajectory_ranker.train_trajectory_ranks(X_train, y_train, X_cal, y_cal)
    tds_train = trajectory_ranker.predict(X_train)
    tds_cal = trajectory_ranker.predict(X_cal)
    tds_test = trajectory_ranker.predict(X_test)

    ret |= {
        'tds_train': tds_train,
        'tds_cal': tds_cal,
        'tds_test': tds_test
    }

    return ret
