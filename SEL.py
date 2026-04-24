import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
import time
import copy
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from scipy.stats import randint, uniform
import warnings

warnings.filterwarnings('ignore')


# 随机划分法划分训练集和测试集
def random_split(data_file='data.xlsx', test_size=0.3, random_state=40):
    """
    从单个Excel文件加载数据，用随机划分法划分训练集和测试集
    """
    try:
        # 读取Excel文件（第一行为表头）
        data = pd.read_excel(data_file)

        # 提取数据：第一列为小区编号，第二列为指标，第三列及以后为变量
        community_ids = data.iloc[:, 0].values.ravel()  # 第一列作为小区编号
        y = data.iloc[:, 1].values.ravel()  # 第二列作为因变量（指标）
        X = data.iloc[:, 2:].values  # 第三列及以后作为自变量（变量）
        feature_names = data.columns[2:].tolist()  # 特征名称
        n_samples = len(y)

        # 使用sklearn的train_test_split进行随机划分
        X_train, X_test, y_train, y_test, community_ids_train, community_ids_test = train_test_split(
            X, y, community_ids,
            test_size=test_size,
            random_state=random_state,
            shuffle=True
        )

        print(f"数据加载与随机划分完成:")
        print(f"总样本数: {n_samples}")
        print(f"训练集: {X_train.shape[0]}个样本, {X_train.shape[1]}个特征")
        print(f"测试集: {X_test.shape[0]}个样本, {X_test.shape[1]}个特征")
        print(f"划分比例: 训练集{1 - test_size:.0%} | 测试集{test_size:.0%}")
        print(f"随机种子: {random_state}")

        # 创建训练集和测试集的DataFrame
        community_id_name = data.columns[0]  # 小区编号列名
        target_name = data.columns[1]  # 目标变量名称

        # 训练集DataFrame
        train_df = pd.DataFrame(X_train, columns=feature_names)
        train_df.insert(0, target_name, y_train)  # 在第一列插入目标变量
        train_df.insert(0, community_id_name, community_ids_train)  # 在最前面插入小区编号

        # 测试集DataFrame
        test_df = pd.DataFrame(X_test, columns=feature_names)
        test_df.insert(0, target_name, y_test)  # 在第一列插入目标变量
        test_df.insert(0, community_id_name, community_ids_test)  # 在最前面插入小区编号

        # 保存划分的数据集到Excel
        split_data_file = "数据集划分结果.xlsx"
        with pd.ExcelWriter(split_data_file) as writer:
            train_df.to_excel(writer, sheet_name='训练集', index=False)
            test_df.to_excel(writer, sheet_name='测试集', index=False)
            # 添加划分信息表
            split_info = pd.DataFrame({
                '项目': ['总样本数', '训练集样本数', '测试集样本数', '特征数', '划分比例', '随机种子', '划分方法'],
                '数值': [n_samples, len(y_train), len(y_test), X_train.shape[1],
                         f'{1 - test_size:.0%}:{test_size:.0%}', random_state, '随机划分']
            })
            split_info.to_excel(writer, sheet_name='划分信息', index=False)

        print(f"数据集划分结果已保存到: {split_data_file}")

        return X_train, X_test, y_train, y_test, train_df, test_df, community_ids_train, community_ids_test

    except Exception as e:
        print(f"数据处理失败: {str(e)}")
        raise


class BaseModelTemplate:
    """基模型模板类，所有基模型继承此类以保证接口一致性"""

    def __init__(self):
        self.models = []  # 存储交叉验证的模型
        self.train_time = 0  # 总训练时间
        self.scaler = None  # 标准化器（如需要）

    def fit(self, X, y, use_cv=True):
        """训练模型的接口方法，use_cv控制是否使用交叉验证"""
        pass

    def predict(self, X):
        """预测接口方法"""
        pass


class OptimizedPLSModel(BaseModelTemplate):
    """优化版的PLS回归模型（改进版）"""

    def __init__(self, n_trials=20):
        super().__init__()
        self.n_trials = n_trials
        self.optimal_n_components = None
        self.best_score = float('inf')

    def optimize_params(self, X, y):
        """使用更稳健的交叉验证优化PLS参数"""
        print("开始优化PLS参数...")

        # 数据标准化
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # 限制主成分数范围，避免过拟合
        max_components = min(X.shape[1], 15, len(y) - 5)
        n_components_range = range(1, max_components + 1)

        print(f"主成分数搜索范围: 1-{max_components}")

        best_scores = []

        for n_components in n_components_range:
            if n_components >= len(y) - 3:  # 确保有足够的样本
                continue

            try:
                # 使用5折交叉验证
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                fold_scores = []

                for train_idx, val_idx in kf.split(X_scaled):
                    X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
                    y_tr, y_val = y[train_idx], y[val_idx]

                    # 训练PLS模型
                    pls = PLSRegression(n_components=n_components)
                    pls.fit(X_tr, y_tr)

                    # 预测并计算RMSE
                    y_pred = pls.predict(X_val).ravel()
                    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                    fold_scores.append(rmse)

                avg_rmse = np.mean(fold_scores)
                std_rmse = np.std(fold_scores)

                # 选择RMSE小且稳定的参数
                score = avg_rmse + 0.1 * std_rmse  # 更注重平均值

                if score < self.best_score:
                    self.best_score = score
                    self.optimal_n_components = n_components

                best_scores.append((n_components, avg_rmse, std_rmse))

            except Exception as e:
                continue

        # 如果没有找到合适参数，使用保守值
        if self.optimal_n_components is None:
            self.optimal_n_components = min(5, max_components, len(y) - 3)
            print(f"使用默认主成分数: {self.optimal_n_components}")

        print(f"PLS优化完成: 最优主成分数 = {self.optimal_n_components}, 评分 = {self.best_score:.4f}")

        return self.optimal_n_components

    def fit(self, X, y, use_cv=True, n_folds=5):
        start_time = time.time()
        self.models = []

        # 确保有标准化器
        if self.scaler is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)

        # 参数优化（如果需要）
        if self.optimal_n_components is None:
            self.optimize_params(X, y)

        # 最终的主成分数选择（确保合理性）
        final_n_components = max(1, min(self.optimal_n_components,
                                        min(10, X.shape[1], len(y) - 3)))

        print(f"最终使用主成分数: {final_n_components}")

        if not use_cv:
            # 单模型训练
            model = PLSRegression(n_components=final_n_components)
            model.fit(X_scaled, y)
            self.models.append(model)

            # 检查训练集性能但不强制修改
            y_pred = model.predict(X_scaled).ravel()
            train_r2 = r2_score(y, y_pred)
            print(f"PLS训练集R²: {train_r2:.4f}")

            if train_r2 < 0:
                print("注意: PLS训练集R²为负，但继续使用该模型")

        else:
            # 交叉验证训练
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

            for train_idx, _ in kf.split(X_scaled):
                X_tr = X_scaled[train_idx]
                y_tr = y[train_idx]

                model = PLSRegression(n_components=final_n_components)
                model.fit(X_tr, y_tr)
                self.models.append(model)

        self.train_time = time.time() - start_time
        return self

    def predict(self, X):
        """使用所有模型平均预测"""
        if not self.models:
            raise ValueError("模型尚未训练")

        X_scaled = self.scaler.transform(X)
        preds = []

        for model in self.models:
            pred = model.predict(X_scaled).ravel()
            preds.append(pred)

        return np.mean(preds, axis=0)


class OptimizedRidgeModel(BaseModelTemplate):
    """优化版的岭回归模型（改进版）"""

    def __init__(self, n_trials=30):
        super().__init__()
        self.n_trials = n_trials
        self.optimal_alpha = None

    def optimize_params(self, X, y):
        """随机搜索优化alpha参数"""
        print("开始优化Ridge参数...")

        # 数据标准化
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # 更宽的alpha范围，确保找到合适的参数
        param_dist = {
            'alpha': np.logspace(-4, 6, 200)  # 扩展范围：10^-4 到 10^6
        }

        ridge = Ridge()
        random_search = RandomizedSearchCV(
            ridge, param_dist, n_iter=self.n_trials,
            scoring='neg_mean_squared_error', cv=5,
            n_jobs=-1, random_state=42
        )

        random_search.fit(X_scaled, y)
        self.optimal_alpha = random_search.best_params_['alpha']
        best_score = np.sqrt(-random_search.best_score_)

        print(f"Ridge优化完成: 最优alpha = {self.optimal_alpha:.6f}, CV_RMSE = {best_score:.4f}")
        return self.optimal_alpha

    def fit(self, X, y, use_cv=True, n_folds=5):
        start_time = time.time()
        self.models = []

        # 数据标准化
        if self.scaler is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)

        # 参数优化
        if self.optimal_alpha is None:
            self.optimize_params(X, y)

        # 确保alpha在合理范围内
        if self.optimal_alpha < 1e-6:
            self.optimal_alpha = 1.0
            print("Alpha过小，使用默认值1.0")
        elif self.optimal_alpha > 1e6:
            self.optimal_alpha = 100.0
            print("Alpha过大，使用默认值100.0")

        if not use_cv:
            model = Ridge(alpha=self.optimal_alpha)
            model.fit(X_scaled, y)
            self.models.append(model)

            # 检查训练集性能
            y_pred = model.predict(X_scaled)
            train_r2 = r2_score(y, y_pred)
            print(f"Ridge训练集R²: {train_r2:.4f}")

        else:
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            for train_idx, _ in kf.split(X_scaled):
                X_tr = X_scaled[train_idx]
                y_tr = y[train_idx]
                model = Ridge(alpha=self.optimal_alpha)
                model.fit(X_tr, y_tr)
                self.models.append(model)

        self.train_time = time.time() - start_time
        return self

    def predict(self, X):
        """使用所有模型平均预测"""
        X_scaled = self.scaler.transform(X)
        preds = [model.predict(X_scaled) for model in self.models]
        return np.mean(preds, axis=0)


class OptimizedRFModel(BaseModelTemplate):
    """优化版的随机森林模型"""

    def __init__(self, n_trials=30):
        super().__init__()
        self.n_trials = n_trials
        self.best_params = None

    def optimize_params(self, X, y):
        """随机搜索优化RF参数"""
        print("开始优化随机森林参数...")
        param_dist = {
            'n_estimators': randint(100, 500),
            'max_depth': [None] + list(range(5, 30)),
            'min_samples_split': randint(2, 20),
            'min_samples_leaf': randint(1, 20),
            'max_features': ['sqrt', 'log2', 0.5, 0.8, None]
        }

        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        random_search = RandomizedSearchCV(
            rf, param_dist, n_iter=self.n_trials,
            scoring='neg_mean_squared_error', cv=5,
            n_jobs=-1, random_state=42
        )

        random_search.fit(X, y)
        self.best_params = random_search.best_params_
        best_score = np.sqrt(-random_search.best_score_)

        print(f"RF优化完成: 最优参数 = {self.best_params}, CV_RMSE = {best_score:.4f}")
        return self.best_params

    def fit(self, X, y, use_cv=True, n_folds=5):
        start_time = time.time()
        self.models = []

        # 参数优化
        if self.best_params is None:
            self.optimize_params(X, y)

        if not use_cv:
            model = RandomForestRegressor(**self.best_params, random_state=42, n_jobs=-1)
            model.fit(X, y)
            self.models.append(model)
        else:
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            for train_idx, _ in kf.split(X):
                X_tr = X[train_idx]
                y_tr = y[train_idx]
                model = RandomForestRegressor(**self.best_params, random_state=42, n_jobs=-1)
                model.fit(X_tr, y_tr)
                self.models.append(model)

        self.train_time = time.time() - start_time
        return self

    def predict(self, X):
        """使用所有模型平均预测"""
        preds = [model.predict(X) for model in self.models]
        return np.mean(preds, axis=0)


class OptimizedLGBModel(BaseModelTemplate):
    """优化版的LightGBM模型"""

    def __init__(self, n_trials=30, random_state=42):
        super().__init__()
        self.n_trials = n_trials
        self.random_state = random_state
        self.best_params = None

    def objective(self, trial, X, y):
        """超参数优化目标函数"""
        params = {
            'boosting_type': 'gbdt',
            'objective': 'regression',
            'metric': 'rmse',
            'num_leaves': trial.suggest_int('num_leaves', 20, 100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.7, 0.9),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.7, 0.9),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 5),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
            'lambda_l1': trial.suggest_float('lambda_l1', 0.1, 1.0),
            'lambda_l2': trial.suggest_float('lambda_l2', 0.1, 1.0),
            'verbose': -1,
            'seed': self.random_state,
            'n_jobs': -1
        }

        # 使用5折交叉验证评估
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

    def optimize_params(self, X, y):
        """使用Optuna进行贝叶斯优化"""
        print("开始优化LightGBM参数...")
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=self.random_state)
        )
        study.optimize(
            lambda trial: self.objective(trial, X, y),
            n_trials=self.n_trials,
            show_progress_bar=True
        )
        self.best_params = study.best_params
        print(f"LightGBM优化完成: 最优参数 = {self.best_params}, 最佳分数 = {study.best_value:.4f}")
        return self.best_params

    def fit(self, X, y, use_cv=True, n_folds=5):
        start_time = time.time()

        # 超参数搜索
        if self.best_params is None:
            self.optimize_params(X, y)

        self.models = []

        # 如果不使用交叉验证，直接训练单一模型
        if not use_cv:
            train_data = lgb.Dataset(X, label=y)
            model = lgb.train(
                self.best_params,
                train_data,
                num_boost_round=1000,
                callbacks=[lgb.log_evaluation(period=0)]
            )
            self.models.append(model)
        else:
            # 使用指定折数进行交叉验证训练
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            for train_idx, _ in kf.split(X):
                X_tr = X[train_idx]
                y_tr = y[train_idx]

                train_data = lgb.Dataset(X_tr, label=y_tr)
                model = lgb.train(
                    self.best_params,
                    train_data,
                    num_boost_round=1000,
                    callbacks=[lgb.log_evaluation(period=0)]
                )
                self.models.append(model)

        self.train_time = time.time() - start_time
        return self

    def predict(self, X):
        """使用所有模型平均预测"""
        preds = [model.predict(X) for model in self.models]
        return np.mean(preds, axis=0)


class OptimizedStackingEnsemble:
    """优化版的堆叠集成模型"""

    def __init__(self, n_folds=5, lgb_n_trials=30, pls_n_trials=20,
                 ridge_n_trials=30, rf_n_trials=30):
        self.n_folds = n_folds
        self.lgb_n_trials = lgb_n_trials
        self.pls_n_trials = pls_n_trials
        self.ridge_n_trials = ridge_n_trials
        self.rf_n_trials = rf_n_trials

        # 初始化优化后的基础模型
        self.base_models = {
            'ridge': OptimizedRidgeModel(n_trials=ridge_n_trials),
            'pls': OptimizedPLSModel(n_trials=pls_n_trials),
            'rf': OptimizedRFModel(n_trials=rf_n_trials),
            'lgb': OptimizedLGBModel(n_trials=lgb_n_trials, random_state=42)
        }

        self.meta_model = LinearRegression()
        self.meta_train_time = 0
        self.train_meta_features = None
        self.test_meta_features = None
        self.final_base_models = {}
        self.train_preds = {}
        self.test_preds = {}
        self.ensemble_train_pred = None
        self.ensemble_test_pred = None
        self.model_metrics = {}

    def check_model_performance(self, X_train, y_train):
        """检查各基础模型性能"""
        print("\n检查基础模型性能...")
        for name, model in self.base_models.items():
            # 训练模型进行检查
            model.fit(X_train, y_train, use_cv=False)
            y_pred = model.predict(X_train)
            r2 = r2_score(y_train, y_pred)

            print(f"{name}模型训练集R²: {r2:.4f}")

            if r2 < 0:
                print(f"  注意: {name}模型R²为负，但继续使用")

    def fit_base_models(self, X_train, y_train):
        """使用交叉验证生成元特征"""
        n_samples = X_train.shape[0]
        n_models = len(self.base_models)
        self.train_meta_features = np.zeros((n_samples, n_models))

        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        fold_indices = list(kf.split(X_train))

        print(f"使用{self.n_folds}折交叉验证生成元特征...")
        model_names = list(self.base_models.keys())

        # 预先存储各模型的最优参数，避免重复优化
        optimized_params = {}
        for name in model_names:
            if hasattr(self.base_models[name], 'best_params') and self.base_models[name].best_params is not None:
                optimized_params[name] = self.base_models[name].best_params
            elif hasattr(self.base_models[name], 'optimal_alpha') and self.base_models[name].optimal_alpha is not None:
                optimized_params[name] = {'alpha': self.base_models[name].optimal_alpha}
            elif hasattr(self.base_models[name], 'optimal_n_components') and self.base_models[
                name].optimal_n_components is not None:
                optimized_params[name] = {'n_components': self.base_models[name].optimal_n_components}

        for fold_idx, (train_idx, val_idx) in enumerate(fold_indices):
            print(f"处理折 {fold_idx + 1}/{self.n_folds}")
            X_tr = X_train[train_idx]
            y_tr = y_train[train_idx]
            X_val = X_train[val_idx]

            fold_preds = []
            for model_idx, name in enumerate(model_names):
                # 创建模型副本
                fold_model = copy.deepcopy(self.base_models[name])

                # 如果已有优化参数，传递给副本
                if name in optimized_params:
                    if name == 'ridge':
                        fold_model.optimal_alpha = optimized_params[name]['alpha']
                    elif name == 'pls':
                        fold_model.optimal_n_components = optimized_params[name]['n_components']
                    elif name in ['rf', 'lgb']:
                        fold_model.best_params = optimized_params[name]

                # 训练模型（不使用交叉验证）
                fold_model.fit(X_tr, y_tr, use_cv=False)
                val_pred = fold_model.predict(X_val)
                fold_preds.append(val_pred)

            # 存储预测结果
            for model_idx, preds in enumerate(fold_preds):
                self.train_meta_features[val_idx, model_idx] = preds

        # 计算各基础模型在训练集上的性能
        for model_idx, name in enumerate(model_names):
            preds = self.train_meta_features[:, model_idx]
            train_rmse = np.sqrt(mean_squared_error(y_train, preds))
            train_r2 = r2_score(y_train, preds)
            self.train_preds[name] = preds
            self.model_metrics[name] = {
                'train_time': 0,
                'train_rmse': train_rmse,
                'train_r2': train_r2
            }
            print(f"  {name} | 训练集RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}")

        return self

    def fit_final_base_models(self, X_train, y_train):
        """使用全量训练集训练最终的基础模型"""
        print("\n使用全量训练集训练最终基模型")
        for name, model in self.base_models.items():
            start_time = time.time()
            print(f"  训练最终{name}模型...")

            # 训练最终模型（不使用交叉验证）
            model.fit(X_train, y_train, use_cv=False)
            self.final_base_models[name] = model
            self.model_metrics[name]['train_time'] = time.time() - start_time
            print(f"  {name}训练完成，耗时: {self.model_metrics[name]['train_time']:.4f}秒")

        return self

    def fit_meta_model(self, y_train):
        """训练元模型"""
        print("\n训练元模型")
        start_time = time.time()

        # 检查元特征的质量
        meta_feature_quality = {}
        for i, name in enumerate(self.base_models.keys()):
            meta_feature = self.train_meta_features[:, i]
            correlation = np.corrcoef(meta_feature, y_train)[0, 1]
            meta_feature_quality[name] = correlation
            print(f"  {name}元特征与目标变量相关性: {correlation:.4f}")

        # 使用交叉验证评估元模型性能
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

        # 使用全部数据训练最终元模型
        self.meta_model.fit(self.train_meta_features, y_train)
        self.meta_train_time = time.time() - start_time

        # 计算集成模型在训练集上的性能
        self.ensemble_train_pred = self.meta_model.predict(self.train_meta_features)
        ensemble_train_rmse = np.sqrt(mean_squared_error(y_train, self.ensemble_train_pred))
        ensemble_train_r2 = r2_score(y_train, self.ensemble_train_pred)

        self.model_metrics['ensemble'] = {
            'train_time': self.meta_train_time,
            'train_rmse': ensemble_train_rmse,
            'train_r2': ensemble_train_r2,
            'meta_cv_rmse': np.mean(meta_scores),
            'meta_feature_quality': meta_feature_quality
        }

        print(f"  元模型5折CV平均RMSE: {np.mean(meta_scores):.4f}")
        print(f"  元模型训练完成，耗时: {self.meta_train_time:.4f}秒")
        print(f"  集成模型训练集RMSE: {ensemble_train_rmse:.4f}, R²: {ensemble_train_r2:.4f}")

        return self

    def predict_test_set(self, X_test):
        """预测测试集"""
        print("\n预测测试集")
        n_models = len(self.final_base_models)
        self.test_meta_features = np.zeros((X_test.shape[0], n_models))

        for model_idx, (name, model) in enumerate(self.final_base_models.items()):
            print(f"  {name}模型预测测试集...")
            preds = model.predict(X_test)
            self.test_preds[name] = preds
            self.test_meta_features[:, model_idx] = preds

        print("  集成模型预测测试集...")
        self.ensemble_test_pred = self.meta_model.predict(self.test_meta_features)

        return self

    def evaluate(self, y_train, y_test, train_df, test_df, community_ids_train, community_ids_test,
                 output_file="优化堆叠模型结果.xlsx"):
        """评估模型性能并保存结果"""
        print("\n计算测试集性能指标")

        # 计算各基础模型在测试集上的性能
        for name, preds in self.test_preds.items():
            test_rmse = np.sqrt(mean_squared_error(y_test, preds))
            test_r2 = r2_score(y_test, preds)
            self.model_metrics[name]['test_rmse'] = test_rmse
            self.model_metrics[name]['test_r2'] = test_r2
            print(f"  {name}测试集RMSE: {test_rmse:.4f}, R²: {test_r2:.4f}")

        # 计算集成模型在测试集上的性能
        ensemble_test_rmse = np.sqrt(mean_squared_error(y_test, self.ensemble_test_pred))
        ensemble_test_r2 = r2_score(y_test, self.ensemble_test_pred)
        self.model_metrics['ensemble']['test_rmse'] = ensemble_test_rmse
        self.model_metrics['ensemble']['test_r2'] = ensemble_test_r2

        print(f"  集成模型测试集RMSE: {ensemble_test_rmse:.4f}, R²: {ensemble_test_r2:.4f}")

        # 准备结果数据
        metrics_data = []
        for name, metrics in self.model_metrics.items():
            row = {
                '模型': name,
                '训练时间(秒)': metrics.get('train_time', 0),
                '训练集RMSE': metrics.get('train_rmse', 0),
                '训练集R²': metrics.get('train_r2', 0),
                '测试集RMSE': metrics.get('test_rmse', 0),
                '测试集R²': metrics.get('test_r2', 0)
            }
            if name == 'ensemble':
                row['元模型CV RMSE'] = metrics.get('meta_cv_rmse', 0)
            metrics_data.append(row)

        metrics_df = pd.DataFrame(metrics_data)
        metrics_df = metrics_df.round({
            '训练时间(秒)': 4,
            '训练集RMSE': 4,
            '训练集R²': 4,
            '测试集RMSE': 4,
            '测试集R²': 4,
            '元模型CV RMSE': 4
        })

        # 准备预测结果数据（包含小区编号）
        community_id_name = train_df.columns[0]  # 小区编号列名
        target_name = train_df.columns[1]  # 目标变量列名

        # 训练集预测结果
        train_results = pd.DataFrame({
            community_id_name: community_ids_train,
            '实测值': y_train
        })
        for name, preds in self.train_preds.items():
            train_results[f'{name}预测值'] = preds
        train_results['集成模型预测值'] = self.ensemble_train_pred

        # 测试集预测结果
        test_results = pd.DataFrame({
            community_id_name: community_ids_test,
            '实测值': y_test
        })
        for name, preds in self.test_preds.items():
            test_results[f'{name}预测值'] = preds
        test_results['集成模型预测值'] = self.ensemble_test_pred

        # 保存到Excel文件（包含多个sheet）
        with pd.ExcelWriter(output_file) as writer:
            # 1. 模型性能指标
            metrics_df.to_excel(writer, sheet_name='模型性能指标', index=False)

            # 2. 训练集预测结果（包含小区编号）
            train_results.to_excel(writer, sheet_name='训练集预测结果', index=False)

            # 3. 测试集预测结果（包含小区编号）
            test_results.to_excel(writer, sheet_name='测试集预测结果', index=False)

            # 4. 原始训练集数据
            train_df.to_excel(writer, sheet_name='原始训练集', index=False)

            # 5. 原始测试集数据
            test_df.to_excel(writer, sheet_name='原始测试集', index=False)

            # 6. 模型参数信息
            param_info = []
            for name, model in self.final_base_models.items():
                if hasattr(model, 'best_params') and model.best_params:
                    param_info.append({'模型': name, '参数': str(model.best_params)})
                elif hasattr(model, 'optimal_alpha') and model.optimal_alpha:
                    param_info.append({'模型': name, '参数': f'alpha: {model.optimal_alpha}'})
                elif hasattr(model, 'optimal_n_components') and model.optimal_n_components:
                    param_info.append({'模型': name, '参数': f'n_components: {model.optimal_n_components}'})
                else:
                    param_info.append({'模型': name, '参数': '无优化参数'})

            param_df = pd.DataFrame(param_info)
            param_df.to_excel(writer, sheet_name='模型参数', index=False)

            # 7. 元特征质量分析
            meta_quality = []
            if 'meta_feature_quality' in self.model_metrics['ensemble']:
                for name, corr in self.model_metrics['ensemble']['meta_feature_quality'].items():
                    meta_quality.append({'基模型': name, '与目标变量相关性': f'{corr:.4f}'})
                meta_df = pd.DataFrame(meta_quality)
                meta_df.to_excel(writer, sheet_name='元特征质量', index=False)

        print(f"\n所有结果已保存到 {output_file}")
        return metrics_df

    def fit(self, X_train, y_train):
        """完整的训练流程"""
        total_start_time = time.time()

        print("开始优化堆叠集成模型训练...")
        print("=" * 50)

        # 0. 检查各模型性能（不强制修改）
        self.check_model_performance(X_train, y_train)

        # 1. 生成元特征
        self.fit_base_models(X_train, y_train)

        # 2. 训练元模型
        self.fit_meta_model(y_train)

        # 3. 训练最终基础模型
        self.fit_final_base_models(X_train, y_train)

        total_time = time.time() - total_start_time
        print(f"\n整个模型训练完成，总耗时: {total_time:.4f}秒")
        print("=" * 50)

        return self


# 主程序
if __name__ == "__main__":
    # 加载数据并按随机划分法（7:3）划分训练集和测试集
    X_train, X_test, y_train, y_test, train_df, test_df, community_ids_train, community_ids_test = random_split()

    # 初始化并训练优化版的堆叠模型
    model = OptimizedStackingEnsemble(
        n_folds=5,
        lgb_n_trials=30,
        pls_n_trials=20,
        ridge_n_trials=30,
        rf_n_trials=30
    )

    # 训练模型
    model.fit(X_train, y_train)

    # 预测测试集并评估
    model.predict_test_set(X_test)
    results = model.evaluate(y_train, y_test, train_df, test_df, community_ids_train, community_ids_test)

    print("\n训练完成！")
    print("生成的文件：")
    print("1. 数据集划分结果.xlsx - 包含原始的训练集和测试集划分")
    print("2. 优化堆叠模型结果.xlsx - 包含模型性能指标和预测结果")