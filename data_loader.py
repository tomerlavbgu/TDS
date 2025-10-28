"""
Data Loading Utilities for Active Learning

Functions for loading and preprocessing datasets,
including synthetic data generation and real dataset loaders.
"""
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional

from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_regression, fetch_california_housing, make_classification, make_blobs
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, MinMaxScaler
import logging
from ucimlrepo import fetch_ucirepo           # new import
from pathlib import Path


_DATA_CACHE = './Data'

logger = logging.getLogger('active_learning')

class DatasetLoaderBase:
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def fetch_dataset(self):
        if Path(f'Data/{self.config["dataset"]}/X_all.npy').exists():
            X = np.load(f'{_DATA_CACHE}/{self.config["dataset"]}/X_all.npy')
            y = np.load(f'{_DATA_CACHE}/{self.config["dataset"]}/y_all.npy')
            return self.split_data(X, y)
        elif Path(f'Data/{self.config["dataset"]}/all_data.csv').exists():
            df = pd.read_csv(f'{_DATA_CACHE}/{self.config["dataset"]}/all_data.csv')
            if 'id' in df.columns:
                df.drop(columns=['id'], inplace=True)
            X = df.drop(columns=['target']).values
            y = df['target'].values
            np.save(f'{_DATA_CACHE}/{self.config["dataset"]}/X_all.npy', X)
            np.save(f'{_DATA_CACHE}/{self.config["dataset"]}/y_all.npy', y)
            return self.split_data(X, y)
        return None

    def split_data(self, X, y):
        # Split data
        test_size = self.config.get('test_size', 0.3)
        initial_labeled_size = self.config.get('initial_labeled_size', 0.2)

        task = self.config.get('task', 'classification')
        stratify = y if task == 'classification' else None
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.config.get('random_state', 42), stratify=stratify
        )

        stratify = y_temp if task == 'classification' else None
        X_train, X_pool, y_train, y_pool = train_test_split(
            X_temp, y_temp,
            train_size=int(initial_labeled_size*len(X)),
            random_state=self.config.get('random_state', 42), stratify=stratify
        )

        logger.info(f"{self.config['dataset']} splits: Train={len(X_train)}, Pool={len(X_pool)}, Test={len(X_test)}")

        return X_train, X_test, y_train, y_test, X_pool, y_pool

    def process_downloaded_data(self, X, y):
        if self.config.get('standardize_features', True):
            # Convert to DataFrame if not already
            X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
            # Identify numerical columns
            numerical_mask = X_df.select_dtypes(include=['int64', 'float64']).columns
            # Scale only numerical columns
            if len(numerical_mask) > 0:
                scaler = StandardScaler()
                X_df[numerical_mask] = scaler.fit_transform(X_df[numerical_mask])
            X = X_df.values

        return self.split_data(X, y)

    def process_downloaded_df(self, df, target_col, remove=None):
        #  ️  Make sure all date-like columns are proper datetimes
        for col in df.columns:
            if df[col].dtype == "object":
                try:
                    df[col] = pd.to_datetime(df[col], errors="raise")
                except (ValueError, TypeError):
                    pass  # leave non-date columns untouched

        date_cols = df.select_dtypes(include="datetime64[ns]").columns
        df[date_cols] = df[date_cols].apply(lambda s: s.dt.dayofyear)

        drop = [target_col]
        if remove is not None:
            drop += remove
        X = df.drop(columns=drop).values
        y = df[target_col].values

        return self.process_downloaded_data(X, y)

    def load_uci_dataset(self,
                         uci_id: int,
                         target_col: str,
                         file_name: str,
                         delimiter: str = ",",
                         remove: list = None) -> Tuple[np.ndarray, ...]:
        local = f'{_DATA_CACHE}/{self.config["dataset"]}/{file_name}'
        if not Path(local).exists():
            ds = fetch_ucirepo(id=uci_id)
            urlretrieve(ds.metadata.data_url, local)

        if self.config['dataset'] == 'year_prediction_msd':
            df = pd.read_csv(local, sep=delimiter, header=None)
            df.columns = [target_col] + [f"f{i}" for i in range(df.shape[1] - 1)]
        else:
            df = pd.read_csv(local, sep=delimiter)

        return self.process_downloaded_df(df, target_col, remove)

class DatasetLoaderRegression(DatasetLoaderBase):

    def load_benchmark_dataset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load benchmark regression datasets.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, X_pool, y_pool)
        """

        dataset_name = self.config['dataset']
        Path(f'{_DATA_CACHE}/{self.config["dataset"]}').mkdir(exist_ok=True)

        logger.info(f"Loading benchmark dataset: {dataset_name}")

        loaders = {
            'year_prediction_msd':      self.load_year_prediction_msd,
            'ct_slice':                 self.load_ct_slice_localization,
            'protein_tertiary':         self.load_protein_tertiary_structure,
            'superconductivity':        self.load_superconductivity_data,
            'california_housing':       self.load_california_housing_data,
            'bike_sharing_daily':       self.load_bike_sharing_daily_data,
            'wine_quality':             self.load_wine_quality_data,
            'synthetic':                self.load_sample_data,
            'complex':                  self.generate_complex_regression_data,
            'diabetes':                 self.load_diabetes_data,
            'russian_housing':          self.load_russian_housing
        }
        if dataset_name not in loaders:
            logger.warning(f"Unknown dataset {dataset_name}, defaulting to synthetic.")
            dataset_name = 'synthetic'
        return loaders[dataset_name]()

    def load_sample_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load sample regression data based on configuration.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, X_pool, y_pool)
        """
        logger.info("Loading sample regression data")

        # Generate synthetic regression data
        X, y = make_regression(
            n_samples=self.config.get('n_samples', 2000),
            n_features=self.config.get('n_features', 20),
            n_informative=self.config.get('n_informative', 15),
            n_targets=self.config.get('n_targets', 1),
            noise=self.config.get('noise', 0.1),
            random_state=self.config.get('random_state', 42)
        )

        return self.split_data(X, y)

    def load_california_housing_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load California housing dataset for regression.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, X_pool, y_pool)
        """
        logger.info("Loading California housing dataset")

        # Load the dataset
        housing = fetch_california_housing()
        X, y = housing.data, housing.target

        return self.process_downloaded_data(X, y)

    def load_year_prediction_msd(self):
        return self.load_uci_dataset(
            uci_id=203,
            target_col='year',
            file_name='YearPredictionMSD.txt',
            delimiter=','
        )

    def load_ct_slice_localization(self):
        return self.load_uci_dataset(
            uci_id=206,
            target_col='reference',
            file_name='slice_localization_data.csv'
        )

    def load_protein_tertiary_structure(self):
        return self.load_uci_dataset(
            uci_id=265,
            target_col='RMSD',
            file_name='CASP.csv'
        )

    def load_superconductivity_data(self):
        return self.load_uci_dataset(
            uci_id=464,
            target_col='critical_temp',
            file_name='train.csv'
        )

    def load_bike_sharing_daily_data(self):
        return self.load_uci_dataset(
            uci_id=275,
            target_col='cnt',
            file_name='day.csv',
            remove=['instant', 'casual','registered']
        )

    def load_wine_quality_data(self):
        # combine red + white
        def _dl(fname, url):
            p = f'{_DATA_CACHE}/wine_quality/{fname}'
            if not Path(p).exists():
                urlretrieve(url, p)
            return pd.read_csv(p, sep=';')
        red  = _dl('wine_red.csv',  'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv')
        white = _dl('wine_white.csv', 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv')
        df = pd.concat([red, white], ignore_index=True)

        return self.process_downloaded_df(df, 'quality')

    def load_diabetes_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load diabetes dataset for regression.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, X_pool, y_pool)
        """
        from sklearn.datasets import load_diabetes

        logger.info("Loading diabetes dataset")

        diabetes = load_diabetes()
        X, y = diabetes.data, diabetes.target

        return self.process_downloaded_data(X, y)

    def generate_complex_regression_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate complex synthetic regression data with nonlinear relationships.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, X_pool, y_pool)
        """
        logger.info("Generating complex regression data")

        n_samples = self.config.get('n_samples', 2000)
        n_features = self.config.get('n_features', 10)
        noise = self.config.get('noise', 0.1)
        random_state = self.config.get('random_state', 42)

        np.random.seed(random_state)

        # Generate features
        X = np.random.randn(n_samples, n_features)

        # Create complex nonlinear target
        y = (X[:, 0] ** 2 +
             2 * X[:, 1] * X[:, 2] +
             np.sin(X[:, 3]) * 5 +
             np.exp(X[:, 4] / 3) +
             X[:, 5] * X[:, 6] * X[:, 7])

        # Add interaction terms if more features exist
        if n_features > 8:
            for i in range(8, min(n_features, 12)):
                y += X[:, i] * np.cos(X[:, i-1])

        # Add noise
        y += np.random.normal(0, noise * np.std(y), n_samples)

        return self.split_data(X, y)

    def load_russian_housing(self):
        df = pd.read_csv(f'{_DATA_CACHE}/russian_housing/train_set_preprocessed.csv').sort_values("timestamp").drop(columns=["timestamp"])
        initial_labeled_size = int(self.config.get('initial_labeled_size', 0.2) * len(df))
        test_size = int(self.config.get('test_size', 0.2) * len(df))
        pool_size = len(df) - initial_labeled_size - test_size
        X_temp, y_temp = df.iloc[:(initial_labeled_size+pool_size), :-1], df.iloc[:(initial_labeled_size+pool_size), -1]
        X_test, y_test = df.iloc[(initial_labeled_size+pool_size):, :-1], df.iloc[(initial_labeled_size+pool_size):, -1]
        X_train, X_pool, y_train, y_pool = train_test_split(
            X_temp, y_temp,
            train_size=int(initial_labeled_size),
            random_state=self.config.get('random_state', 42)
        )

        return X_train.values, X_test.values, y_train.values, y_test.values, X_pool.values, y_pool.values

    def load_local_data(self, data_file, label):
        folder = self.config['dataset']
        df = pd.read_csv(f'{_DATA_CACHE}/{folder}/{data_file}.csv')
        df = pd.get_dummies(df)
        cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        df[cat_cols] = df[cat_cols].apply(lambda s: s.astype("category"))

        X = df.drop(columns=[label]).values
        y = df[label].values
        return self.process_downloaded_data(X, y)


class DatasetLoaderClassification(DatasetLoaderBase):
    def load_benchmark_dataset(self) -> Tuple[np.ndarray, ...]:
        """
        Load benchmark regression datasets.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, X_pool, y_pool)
        """

        dataset_name = self.config['dataset']
        Path(f'{_DATA_CACHE}/{self.config["dataset"]}').mkdir(exist_ok=True)

        logger.info(f"Loading benchmark dataset: {dataset_name}")

        loaders = {
            'synthetic':                self.load_sample_data,
            'complex':                  self.generate_challenging_dataset,
        }

        if dataset_name in loaders:
            return loaders[dataset_name]()
        else:
            ret = self.fetch_dataset()
            if ret is None:
                raise ValueError(f"Dataset {dataset_name} not found in local cache.")
            return ret


    @staticmethod
    def preprocess_data(X, y):
        """Preprocess dataset for XGBoost training"""

        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

        logger.info(f"Categorical columns: {len(categorical_cols)}")
        logger.info(f"Numerical columns: {len(numerical_cols)}")

        # Define preprocessing pipelines
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        # Combine preprocessing steps
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_cols),
                ('cat', categorical_transformer, categorical_cols)
            ])

        # Process target for classification
        le = None
        if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
            y_col = y.columns[0]

            if y.dtypes[0] == 'object' or y.dtypes[0] == 'category':
                le = LabelEncoder()
                y = pd.DataFrame({y_col: le.fit_transform(y[y_col])})
                logger.info(f"Target classes: {le.classes_}")

        # Transform features
        X_processed = preprocessor.fit_transform(X)

        # Convert target to numpy array if DataFrame
        if isinstance(y, pd.DataFrame):
            y = y.values.ravel()

        logger.info(f"Processed data shape: {X_processed.shape}")

        return X, y

    def load_sample_data(self) -> Tuple[np.ndarray, ...]:
        """
        Load or generate sample data for active learning experiments.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, X_pool, y_pool)
        """
        # Generate synthetic dataset
        X, y = make_classification(
            n_samples=self.config['n_samples'],
            n_features=self.config['n_features'],
            n_informative=self.config['n_informative'],
            n_redundant=self.config['n_redundant'],
            n_classes=self.config['n_classes'],
            class_sep=self.config['class_sep'],
            random_state=self.config['random_state']
        )

        return self.split_data(X, y)

    def generate_challenging_dataset(self) -> Tuple[np.ndarray, ...]:
        """
        Generate challenging datasets for testing active learning methods.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, X_pool, y_pool)
        """
        n_samples = self.config['n_samples']
        n_features = self.config['n_features']
        random_state = self.config['random_state']
        difficulty_type = self.config['difficulty_type']

        np.random.seed(random_state)

        if difficulty_type == 'overlapping':
            # Overlapping classes with low separation
            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=n_features//2,
                n_redundant=n_features//4,
                n_classes=2,
                class_sep=0.3,  # Low separation
                random_state=random_state
            )

        elif difficulty_type == 'imbalanced':
            # Imbalanced classes
            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=n_features//2,
                n_redundant=n_features//4,
                n_classes=2,
                weights=[0.9, 0.1],  # 90% class 0, 10% class 1
                random_state=random_state
            )

        elif difficulty_type == 'noisy':
            # Clean dataset with added noise
            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_informative=n_features//2,
                n_redundant=n_features//4,
                n_classes=2,
                class_sep=0.8,
                flip_y=0.15,  # 15% label noise
                random_state=random_state
            )

            # Add feature noise
            noise_scale = 0.5
            X += np.random.normal(0, noise_scale, X.shape)

        elif difficulty_type == 'nonlinear':
            # Nonlinear decision boundary using blobs
            centers = [(0, 0), (1, 1), (0, 1), (1, 0)]
            X, _ = make_blobs(
                n_samples=n_samples,
                centers=centers,
                n_features=2,
                cluster_std=0.8,
                random_state=random_state
            )

            # Add more features
            if n_features > 2:
                extra_features = np.random.normal(0, 1, (n_samples, n_features - 2))
                X = np.column_stack([X, extra_features])

            # Create nonlinear labels
            y = ((X[:, 0] - 0.5)**2 + (X[:, 1] - 0.5)**2 > 0.3).astype(int)

        else:
            raise ValueError(f"Unknown difficulty type: {difficulty_type}")

        logger.info(f"Generated {difficulty_type} dataset: {X.shape}, class distribution: {np.bincount(y)}")

        return self.split_data(X, y)

    def generate_trajectory_test_dataset(self) -> Tuple[np.ndarray, ...]:
        """
        Generate dataset specifically designed to test trajectory-based methods.
        Creates samples with varying learning dynamics.

        Args:
            config: Configuration dictionary with dataset parameters

        Returns:
            Tuple of (X, y)
        """
        n_samples: int = self.config['n_samples'],
        n_features: int = self.config['n_features'],
        random_state: int = self.config['random_state']
        np.random.seed(random_state)

        # Create base dataset
        X_base, y_base = make_classification(
            n_samples=n_samples//2,
            n_features=n_features,
            n_informative=n_features//2,
            n_redundant=n_features//4,
            n_classes=2,
            class_sep=0.8,
            random_state=random_state
        )

        # Add samples near decision boundary (should have complex trajectories)
        n_boundary = n_samples//4
        boundary_indices = np.random.choice(len(X_base), n_boundary, replace=False)
        X_boundary = X_base[boundary_indices].copy()
        y_boundary = y_base[boundary_indices].copy()

        # Perturb boundary samples slightly
        perturbation = np.random.normal(0, 0.1, X_boundary.shape)
        X_boundary += perturbation

        # Add some outliers (should have unstable trajectories)
        n_outliers = n_samples//4
        X_outliers = np.random.normal(0, 3, (n_outliers, n_features))
        y_outliers = np.random.randint(0, 2, n_outliers)

        # Combine all samples
        X = np.vstack([X_base, X_boundary, X_outliers])
        y = np.hstack([y_base, y_boundary, y_outliers])

        # Shuffle
        shuffle_idx = np.random.permutation(len(X))
        X = X[shuffle_idx]
        y = y[shuffle_idx]

        logger.info(f"Generated trajectory test dataset: {X.shape}")

        return self.split_data(X, y)
