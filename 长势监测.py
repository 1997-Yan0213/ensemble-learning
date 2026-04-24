import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
import time
import copy
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
import warnings

warnings.filterwarnings('ignore')


class BaseModelTemplate:
    """Base model template class, ensuring interface consistency for all base models"""

    def __init__(self):
        self.models = []  # Store cross-validation models
        self.train_time = 0  # Total training time
        self.scaler = None  # Standardizer (if needed)

    def fit(self, X, y, use_cv=True):
        """Training interface method, use_cv controls cross-validation"""
        pass

    def predict(self, X):
        """Prediction interface method"""
        pass

    def get_params(self):
        """Get final parameters used by the model (to be implemented by subclasses)"""
        pass


class PLSMode(BaseModelTemplate):
    """PLS Regression Model"""

    def __init__(self):
        super().__init__()
        self.optimal_n_components = None

    def fit(self, X, y, use_cv=True, n_folds=5, n_components_range=range(1, 21)):
        """Train model, use cross-validation if use_cv=True"""
        start_time = time.time()
        self.models = []
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Determine optimal number of components
        best_rmse = float('inf')
        best_n = 1
        for n_components in n_components_range:
            pls = PLSRegression(n_components=n_components)
            pls.fit(X_scaled, y)
            y_pred = pls.predict(X_scaled)
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            if rmse < best_rmse:
                best_rmse = rmse
                best_n = n_components
        self.optimal_n_components = best_n

        # Train single model if not using CV
        if not use_cv:
            model = PLSRegression(n_components=self.optimal_n_components)
            model.fit(X_scaled, y)
            self.models.append(model)
        else:
            # Train with cross-validation
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            for train_idx, _ in kf.split(X_scaled):
                X_tr = X_scaled[train_idx]
                y_tr = y[train_idx]

                model = PLSRegression(n_components=self.optimal_n_components)
                model.fit(X_tr, y_tr)
                self.models.append(model)

        self.train_time = time.time() - start_time
        return self

    def predict(self, X):
        """Average predictions from all models"""
        X_scaled = self.scaler.transform(X)
        preds = [model.predict(X_scaled) for model in self.models]
        return np.mean(preds, axis=0).flatten()

    def get_params(self):
        """Get final parameters of PLS model"""
        return {
            'n_components': self.optimal_n_components
        }


class RidgeModel(BaseModelTemplate):
    """Ridge Regression Model"""

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def fit(self, X, y, use_cv=True, n_folds=5):
        """Train model, use cross-validation if use_cv=True"""
        start_time = time.time()
        self.models = []
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Train single model if not using CV
        if not use_cv:
            model = Ridge(alpha=self.alpha)
            model.fit(X_scaled, y)
            self.models.append(model)
        else:
            # Train with cross-validation
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            for train_idx, _ in kf.split(X_scaled):
                X_tr = X_scaled[train_idx]
                y_tr = y[train_idx]

                model = Ridge(alpha=self.alpha)
                model.fit(X_tr, y_tr)
                self.models.append(model)

        self.train_time = time.time() - start_time
        return self

    def predict(self, X):
        """Average predictions from all models"""
        X_scaled = self.scaler.transform(X)
        preds = [model.predict(X_scaled) for model in self.models]
        return np.mean(preds, axis=0)

    def get_params(self):
        """Get final parameters of Ridge model"""
        return {
            'alpha': self.alpha
        }


class RFModel(BaseModelTemplate):
    """Random Forest Regressor"""

    def __init__(self):
        super().__init__()
        # Record RF parameters
        self.rf_params = {
            'n_estimators': 300,
            'min_samples_leaf': 15,
            'max_depth': None,
            'max_features': None,
            'min_samples_split': 2,
            'random_state': 42,
            'n_jobs': -1
        }

    def fit(self, X, y, use_cv=True, n_folds=5):
        """Train model, use cross-validation if use_cv=True"""
        start_time = time.time()
        self.models = []

        # Train single model if not using CV
        if not use_cv:
            model = RandomForestRegressor(**self.rf_params)
            model.fit(X, y)
            self.models.append(model)
        else:
            # Train with cross-validation
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            for train_idx, _ in kf.split(X):
                X_tr = X[train_idx]
                y_tr = y[train_idx]

                model = RandomForestRegressor(**self.rf_params)
                model.fit(X_tr, y_tr)
                self.models.append(model)

        self.train_time = time.time() - start_time
        return self

    def predict(self, X):
        """Average predictions from all models"""
        preds = [model.predict(X) for model in self.models]
        return np.mean(preds, axis=0)

    def get_params(self):
        """Get final parameters of Random Forest model"""
        return self.rf_params.copy()


class LGBModel(BaseModelTemplate):
    """LightGBM Model"""

    def __init__(self, n_trials=30, random_state=42):
        super().__init__()
        self.n_trials = n_trials
        self.random_state = random_state
        self.best_params = None
        # Base parameters
        self.base_params = {
            'boosting_type': 'gbdt',
            'objective': 'regression',
            'metric': 'rmse',
            'verbose': -1,
            'seed': self.random_state,
            'n_jobs': -1
        }

    def objective(self, trial, X, y):
        """Hyperparameter optimization objective function"""
        params = self.base_params.copy()
        params.update({
            'num_leaves': trial.suggest_int('num_leaves', 20, 100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.7, 0.9),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.7, 0.9),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 5),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
            'lambda_l1': trial.suggest_float('lambda_l1', 0.1, 1.0),
            'lambda_l2': trial.suggest_float('lambda_l2', 0.1, 1.0),
            'max_depth': None
        })

        # Evaluate with 5-fold cross-validation
        kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
        rmse_scores = []

        for train_idx, val_idx in kf.split(X):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            train_data = lgb.Dataset(X_tr, label=y_tr)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

            model = lgb.train(
                params,
                train_data,
                num_boost_round=1000,
                valid_sets=[val_data],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=20, verbose=False),
                    lgb.log_evaluation(period=0)
                ]
            )

            val_pred = model.predict(X_val)
            rmse_scores.append(np.sqrt(mean_squared_error(y_val, val_pred)))

        return np.mean(rmse_scores)

    def fit(self, X, y, use_cv=True, n_folds=5):
        """Train model, use cross-validation if use_cv=True"""
        start_time = time.time()

        # Hyperparameter search (only for first CV training)
        if use_cv and (self.best_params is None):
            study = optuna.create_study(
                direction='minimize',
                sampler=optuna.samplers.TPESampler(seed=self.random_state)
            )
            study.optimize(
                lambda trial: self.objective(trial, X, y),
                n_trials=self.n_trials,
                show_progress_bar=False
            )
            self.best_params = study.best_params

        self.models = []
        # Complete training parameters
        train_params = self.base_params.copy()
        if self.best_params:
            train_params.update(self.best_params)

        # Train single model if not using CV
        if not use_cv:
            train_data = lgb.Dataset(X, label=y)
            model = lgb.train(
                train_params,
                train_data,
                num_boost_round=1000,
                callbacks=[lgb.log_evaluation(period=0)]
            )
            self.models.append(model)
        else:
            # Train with cross-validation
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            for train_idx, _ in kf.split(X):
                X_tr = X[train_idx]
                y_tr = y[train_idx]

                train_data = lgb.Dataset(X_tr, label=y_tr)
                model = lgb.train(
                    train_params,
                    train_data,
                    num_boost_round=1000,
                    callbacks=[lgb.log_evaluation(period=0)]
                )
                self.models.append(model)

        self.train_time = time.time() - start_time
        return self

    def predict(self, X):
        """Average predictions from all models"""
        preds = [model.predict(X) for model in self.models]
        return np.mean(preds, axis=0)

    def get_params(self):
        """Get final parameters of LightGBM model"""
        final_params = self.base_params.copy()
        if self.best_params:
            final_params.update(self.best_params)
        return final_params


class StackingEnsemble:
    def __init__(self, n_folds=5, lgb_n_trials=30, ridge_alpha=1.0):
        # Number of cross-validation folds for stacking framework
        self.n_folds = n_folds
        self.lgb_n_trials = lgb_n_trials

        # Initialize base models
        self.base_models = {
            'ridge': RidgeModel(alpha=ridge_alpha),
            'pls': PLSMode(),
            'rf': RFModel(),
            'lgb': LGBModel(n_trials=lgb_n_trials, random_state=42)
        }

        # Initialize meta model
        self.meta_model = LinearRegression()
        self.meta_train_time = 0

        # Storage for results
        self.train_meta_features = None  # Meta features for training set
        self.test_meta_features = None  # Meta features for test set
        self.final_base_models = {}  # Final trained base models (full training set)

        # Prediction results
        self.train_preds = {}  # Base model predictions on training set (CV generated)
        self.test_preds = {}  # Base model predictions on test set
        self.ensemble_train_pred = None  # Ensemble predictions on training set
        self.ensemble_test_pred = None  # Ensemble predictions on test set

        # Performance metrics
        self.model_metrics = {}  # Performance metrics for each model
        # Model parameters storage
        self.model_parameters = {}  # Final parameters used by each model

    def fit_base_models(self, X_train, y_train):
        """Train base models and generate meta features with unified CV splits"""
        n_samples = X_train.shape[0]
        n_models = len(self.base_models)
        self.train_meta_features = np.zeros((n_samples, n_models))

        # Create unified CV splits
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        fold_indices = list(kf.split(X_train))
        print(f"Generating meta features with {self.n_folds}-fold cross-validation...")

        # Model names list
        model_names = list(self.base_models.keys())

        # Store LightGBM hyperparameters if optimized
        lgb_params = None
        if 'lgb' in self.base_models and self.base_models['lgb'].best_params:
            lgb_params = self.base_models['lgb'].best_params

        # Train all base models for each fold
        for fold_idx, (train_idx, val_idx) in enumerate(fold_indices):
            print(f"Processing fold {fold_idx + 1}/{self.n_folds}")
            X_tr = X_train[train_idx]
            y_tr = y_train[train_idx]
            X_val = X_train[val_idx]

            # Train all base models on this fold's training set
            fold_preds = []
            for model_idx, name in enumerate(model_names):
                # Clone model to avoid contamination
                fold_model = copy.deepcopy(self.base_models[name])

                # Special handling for LightGBM hyperparameters
                if name == 'lgb' and lgb_params:
                    fold_model.best_params = lgb_params

                # Train model for this fold (no CV)
                fold_model.fit(X_tr, y_tr, use_cv=False)

                # Predict on validation set
                val_pred = fold_model.predict(X_val)
                fold_preds.append(val_pred)

            # Store predictions for this fold
            for model_idx, preds in enumerate(fold_preds):
                self.train_meta_features[val_idx, model_idx] = preds

        # Calculate performance metrics for each base model
        for model_idx, name in enumerate(model_names):
            preds = self.train_meta_features[:, model_idx]
            train_rmse = np.sqrt(mean_squared_error(y_train, preds))
            train_r2 = r2_score(y_train, preds)

            self.train_preds[name] = preds
            self.model_metrics[name] = {
                'train_time': 0,  # To be updated later
                'train_rmse': train_rmse,
                'train_r2': train_r2
            }
            print(f"  {name} | Training RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}")

        return self

    def fit_final_base_models(self, X_train, y_train):
        """Train final base models on full training set"""
        print("\nTraining final base models on full training set")
        for name, model in self.base_models.items():
            start_time = time.time()
            print(f"  Training final {name} model...")

            # Special handling for LightGBM: hyperparameter optimization on first training
            if name == 'lgb' and model.best_params is None:
                print("    Optimizing LightGBM hyperparameters...")
                model.fit(X_train, y_train, use_cv=True)  # Use CV only for optimization
            else:
                model.fit(X_train, y_train, use_cv=False)

            self.final_base_models[name] = model
            self.model_metrics[name]['train_time'] = time.time() - start_time
            # Save final model parameters
            self.model_parameters[name] = model.get_params()
            print(f"  {name} training completed, time: {self.model_metrics[name]['train_time']:.4f}s")
            print(f"  {name} final parameters: {self.model_parameters[name]}")

        # Save meta model parameters
        self.model_parameters['ensemble'] = {
            'meta_model_type': 'LinearRegression',
            'stacking_n_folds': self.n_folds,
            'meta_model_params': self.meta_model.get_params()
        }

        return self

    def fit_meta_model(self, y_train):
        """Train meta model with cross-validation evaluation"""
        print("\nTraining meta model")
        start_time = time.time()

        # Add cross-validation evaluation for meta model
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        meta_scores = []

        for train_idx, val_idx in kf.split(self.train_meta_features):
            X_tr = self.train_meta_features[train_idx]
            y_tr = y_train[train_idx]
            X_val = self.train_meta_features[val_idx]
            y_val = y_train[val_idx]

            meta_model = clone(self.meta_model)
            meta_model.fit(X_tr, y_tr)
            preds = meta_model.predict(X_val)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            meta_scores.append(rmse)

        # Train final meta model on full meta features
        self.meta_model.fit(self.train_meta_features, y_train)
        self.meta_train_time = time.time() - start_time

        # Meta model predictions on training set
        self.ensemble_train_pred = self.meta_model.predict(self.train_meta_features)

        # Calculate ensemble performance on training set
        ensemble_train_rmse = np.sqrt(mean_squared_error(y_train, self.ensemble_train_pred))
        ensemble_train_r2 = r2_score(y_train, self.ensemble_train_pred)

        self.model_metrics['ensemble'] = {
            'train_time': self.meta_train_time,
            'train_rmse': ensemble_train_rmse,
            'train_r2': ensemble_train_r2,
            'meta_cv_rmse': np.mean(meta_scores)
        }

        print(f"  Meta model 5-fold CV average RMSE: {np.mean(meta_scores):.4f}")
        print(f"  Meta model training completed, time: {self.meta_train_time:.4f}s")
        print(f"  Ensemble model training RMSE: {ensemble_train_rmse:.4f}, R²: {ensemble_train_r2:.4f}")
        return self

    def predict_test_set(self, X_test):
        """Predict on test set"""
        print("\nPredicting on test set")
        n_models = len(self.final_base_models)
        self.test_meta_features = np.zeros((X_test.shape[0], n_models))

        # Predict with each base model on test set
        for model_idx, (name, model) in enumerate(self.final_base_models.items()):
            print(f"  Predicting test set with {name} model...")
            preds = model.predict(X_test)
            self.test_preds[name] = preds
            self.test_meta_features[:, model_idx] = preds

        # Predict with ensemble model on test set
        print("  Predicting test set with ensemble model...")
        self.ensemble_test_pred = self.meta_model.predict(self.test_meta_features)
        return self

    def evaluate(self, y_train, y_test, output_file="stacking_model_results.xlsx"):
        """Evaluate all models and save results to Excel"""
        print("\nCalculating test set performance metrics")

        # Calculate performance metrics for each base model on test set
        for name, preds in self.test_preds.items():
            test_rmse = np.sqrt(mean_squared_error(y_test, preds))
            test_r2 = r2_score(y_test, preds)
            self.model_metrics[name]['test_rmse'] = test_rmse
            self.model_metrics[name]['test_r2'] = test_r2
            print(f"  {name} test RMSE: {test_rmse:.4f}, R²: {test_r2:.4f}")

        # Calculate ensemble model performance on test set
        ensemble_test_rmse = np.sqrt(mean_squared_error(y_test, self.ensemble_test_pred))
        ensemble_test_r2 = r2_score(y_test, self.ensemble_test_pred)
        self.model_metrics['ensemble']['test_rmse'] = ensemble_test_rmse
        self.model_metrics['ensemble']['test_r2'] = ensemble_test_r2
        print(f"  Ensemble model test RMSE: {ensemble_test_rmse:.4f}, R²: {ensemble_test_r2:.4f}")

        # Organize performance metrics into DataFrame
        metrics_data = []
        for name, metrics in self.model_metrics.items():
            row = {
                'Model': name,
                'Training Time (s)': metrics.get('train_time', 0),
                'Training RMSE': metrics.get('train_rmse', 0),
                'Training R²': metrics.get('train_r2', 0),
                'Test RMSE': metrics.get('test_rmse', 0),
                'Test R²': metrics.get('test_r2', 0)
            }

            # Add meta model specific metrics
            if name == 'ensemble':
                row['Meta Model CV RMSE'] = metrics.get('meta_cv_rmse', 0)

            metrics_data.append(row)

        metrics_df = pd.DataFrame(metrics_data)
        metrics_df = metrics_df.round({
            'Training Time (s)': 4,
            'Training RMSE': 4,
            'Training R²': 4,
            'Test RMSE': 4,
            'Test R²': 4,
            'Meta Model CV RMSE': 4
        })

        # Organize training set prediction results
        train_results = pd.DataFrame({'Actual': y_train})
        for name, preds in self.train_preds.items():
            train_results[f'{name} Prediction'] = preds
        train_results['Ensemble Prediction'] = self.ensemble_train_pred

        # Organize test set prediction results
        test_results = pd.DataFrame({'Actual': y_test})
        for name, preds in self.test_preds.items():
            test_results[f'{name} Prediction'] = preds
        test_results['Ensemble Prediction'] = self.ensemble_test_pred

        # ========== Core modification: Structured parameter table without Chinese ==========
        # Define core parameters for each model
        core_params = {
            'pls': ['n_components'],
            'ridge': ['alpha'],
            'rf': ['n_estimators', 'min_samples_leaf', 'max_depth', 'max_features', 'min_samples_split'],
            'lgb': ['num_leaves', 'learning_rate', 'feature_fraction', 'bagging_fraction',
                    'bagging_freq', 'min_child_samples', 'lambda_l1', 'lambda_l2', 'max_depth'],
            'ensemble': ['meta_model_type', 'stacking_n_folds']
        }

        # Build structured parameter table
        params_data = []
        for model_name in ['pls', 'ridge', 'rf', 'lgb', 'ensemble']:
            if model_name not in self.model_parameters:
                continue

            params = self.model_parameters[model_name]
            # Iterate through core parameters of the model
            for param_name in core_params[model_name]:
                param_value = params.get(param_name, 'Not set')
                # Format float values
                if isinstance(param_value, float):
                    param_value = round(param_value, 4)
                params_data.append({
                    'Model Name': model_name,
                    'Parameter Name': param_name,
                    'Final Parameter Value': param_value
                })

        params_df = pd.DataFrame(params_data)

        # Save to Excel
        with pd.ExcelWriter(output_file) as writer:
            metrics_df.to_excel(writer, sheet_name='Model Performance', index=False)
            params_df.to_excel(writer, sheet_name='Model Parameters', index=False)
            train_results.to_excel(writer, sheet_name='Training Set Predictions', index=False)
            test_results.to_excel(writer, sheet_name='Test Set Predictions', index=False)

        print(f"\nAll results saved to {output_file}")
        return metrics_df

    def fit(self, X_train, y_train):
        """Complete training process"""
        total_start_time = time.time()

        # Step 1: Generate meta features with unified cross-validation
        self.fit_base_models(X_train, y_train)

        # Step 2: Train meta model (using CV-generated meta features)
        self.fit_meta_model(y_train)

        # Step 3: Train final base models on full dataset
        self.fit_final_base_models(X_train, y_train)

        total_time = time.time() - total_start_time
        print(f"\nComplete model training finished, total time: {total_time:.4f}s")
        return self


def load_data(train_file='Train.xlsx', test_file='Test.xlsx'):
    """Load training and test data"""
    try:
        train_data = pd.read_excel(train_file)
        test_data = pd.read_excel(test_file)

        # Extract target variable (1st column) and features (remaining columns)
        y_train = train_data.iloc[:, 0].values.ravel()
        X_train = train_data.iloc[:, 1:].values
        y_test = test_data.iloc[:, 0].values.ravel()
        X_test = test_data.iloc[:, 1:].values

        print(f"Data loaded successfully:")
        print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")

        return X_train, X_test, y_train, y_test

    except Exception as e:
        print(f"Data loading failed: {str(e)}")
        raise


# Main program
if __name__ == "__main__":
    # Load data
    X_train, X_test, y_train, y_test = load_data()

    # Initialize and train stacking model (5-fold cross-validation)
    model = StackingEnsemble(n_folds=5, lgb_n_trials=30, ridge_alpha=1.0)
    model.fit(X_train, y_train)

    # Predict on test set and evaluate
    model.predict_test_set(X_test)
    model.evaluate(y_train, y_test)