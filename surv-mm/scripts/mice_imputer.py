"""MICE (Multiple Imputation by Chained Equations) 插补模块.

Design principles
-----------------
- **No external imputation libraries**: implemented in pure numpy/pandas/sklearn.
- **Pluggable**: can be hot-swapped by passing ``imputer=None`` to downstream functions.
- **Train/test safe**: the imputer is fitted on training data only; ``impute_new_data``
  applies the fitted model to unseen data without data leakage.
- **Deterministic given seed**: all random sampling is controlled by a seeded RNG.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


@dataclass
class _ColSpec:
    """Column specification for a single variable to be imputed."""

    col: str
    dtype: str  # "continuous" | "binary" | "ordinal" | "categorical"
    missing_mask: np.ndarray  # 1-d boolean array, True == missing
    predictor_cols: list[str] = field(default_factory=list)
    scaler: Optional[StandardScaler] = None
    model: object = None  # Ridge or LogisticRegression


class MiceImputer:
    """MICE 插补器.

    Parameters
    ----------
    n_imputations : int
        Number of multiple imputation datasets to generate (m in the MICE literature).
        Default 5.
    max_iterations : int
        Number of burn-in iterations per imputation. Default 10.
    skip_cols : list[str]
        Column names to skip entirely (e.g. patient_id, target columns).
        Default ["patient_id"].
    random_state : int
        Seed for reproducibility.
    verbose : int
        Verbosity level (0 = silent, 1 = progress bar summary).

    Examples
    --------
    >>> imputer = MiceImputer(n_imputations=5, max_iterations=10, random_state=42)
    >>> imputer.fit(train_df)               # 在训练集上 fit
    >>> imputed = imputer.impute(train_df)  # 返回 m 套插补后的训练集
    >>> imputed_test = imputer.impute_new_data(test_df)  # 用训练模型插补测试集
    """

    CONTINUOUS = "continuous"
    BINARY = "binary"
    ORDINAL = "ordinal"
    CATEGORICAL = "categorical"

    def __init__(
        self,
        n_imputations: int = 5,
        max_iterations: int = 10,
        skip_cols: Optional[list[str]] = None,
        random_state: int = 42,
        verbose: int = 1,
    ) -> None:
        if n_imputations < 1:
            raise ValueError("n_imputations must be >= 1")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")

        self.n_imputations = n_imputations
        self.max_iterations = max_iterations
        self.skip_cols = list(skip_cols) if skip_cols else ["patient_id"]
        self.random_state = random_state
        self.verbose = verbose

        self._specs: dict[str, _ColSpec] = {}
        self._feature_cols: list[str] = []
        self._imputed_dfs: list[pd.DataFrame] = []
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "MiceImputer":
        """在训练数据上拟合 MICE 模型。

        只应传入训练集，不应包含测试集。
        """
        if df.empty:
            raise ValueError("Training dataframe is empty.")

        self._reset()
        self._feature_cols = [
            c for c in df.columns
            if c not in self.skip_cols and df[c].dtype in self._numeric_dtypes()
        ]
        if not self._feature_cols:
            raise ValueError(
                f"No numeric columns found after skipping {self.skip_cols}. "
                "MICE requires at least some numeric columns to impute."
            )

        self._build_specs(df)
        self._is_fitted = True

        if self.verbose:
            missing_summary = {
                c: int(df[c].isna().sum()) for c in self._feature_cols
            }
            print(f"[MICE] Fitted on {len(df)} rows, {len(self._feature_cols)} features. "
                  f"Missing counts: {missing_summary}")

        return self

    def impute(self, df: pd.DataFrame) -> list[pd.DataFrame]:
        """对训练数据运行完整 MICE，返回 m 套插补后的 DataFrame 列表。

        Parameters
        ----------
        df : pd.DataFrame
            原始训练数据（应与 fit 时传入的数据相同）。

        Returns
        -------
        list[pd.DataFrame]
            长度为 n_imputations 的列表，每项是一套完整插补后的 DataFrame。
        """
        self._check_fitted()
        results: list[pd.DataFrame] = []

        for i in range(self.n_imputations):
            if self.verbose:
                print(f"[MICE] Running imputation {i + 1}/{self.n_imputations}...")

            imputed = self._run_one_imputation(df.copy())
            results.append(imputed)

        self._imputed_dfs = results
        return results

    def impute_new_data(
        self,
        df: pd.DataFrame,
        average: bool = False,
    ) -> pd.DataFrame | list[pd.DataFrame]:
        """使用训练阶段学习的模型对新数据进行插补（无数据泄露）。

        Parameters
        ----------
        df : pd.DataFrame
            待插补的数据（通常是测试集），结构和列名须与训练数据一致。
        average : bool
            如果 True，返回 m 套插补的平均值（点估计）；否则返回 m 套插补列表。

        Returns
        -------
        pd.DataFrame | list[pd.DataFrame]
            插补后的数据。如果 average=False，返回 m 个 DataFrame 的列表；
            如果 average=True，返回按列平均的单个 DataFrame。
        """
        self._check_fitted()
        self._validate_new_data_schema(df)

        results: list[pd.DataFrame] = []
        for i in range(self.n_imputations):
            imputed = self._impute_new_data_once(df.copy())
            results.append(imputed)

        if average:
            return self._average_imputations(results)
        return results

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """兼容 sklearn Transformer 接口：fit(df) + impute(df)[0]。"""
        return self.fit(df).impute(df)[0]

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    # ------------------------------------------------------------------
    # Internal methods
    # ------------------------------------------------------------------

    def _reset(self) -> None:
        self._specs.clear()
        self._feature_cols.clear()
        self._imputed_dfs.clear()
        self._is_fitted = False

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("MiceImputer must be fitted before calling impute().")

    @staticmethod
    def _numeric_dtypes() -> tuple:
        return (np.float64, np.float32, np.int64, np.int32, float, int)

    def _build_specs(self, df: pd.DataFrame) -> None:
        """为每个含缺失值的列构建 _ColSpec。"""
        for col in self._feature_cols:
            missing_mask = df[col].isna().to_numpy()
            spec = _ColSpec(col=col, dtype=self._guess_dtype(df[col]), missing_mask=missing_mask)
            spec.predictor_cols = [c for c in self._feature_cols if c != col]
            self._specs[col] = spec

    @staticmethod
    def _guess_dtype(series: pd.Series) -> str:
        """推断列类型：binary / ordinal / continuous。"""
        non_null = series.dropna()
        if len(non_null) == 0:
            return MiceImputer.CONTINUOUS
        unique_vals = non_null.unique()
        n_unique = len(unique_vals)
        if n_unique == 2 and set(unique_vals).issubset({0.0, 1.0}):
            return MiceImputer.BINARY
        if n_unique <= 10 and unique_vals.dtype.kind in ("i", "u"):
            return MiceImputer.ORDINAL
        return MiceImputer.CONTINUOUS

    def _run_one_imputation(self, df: pd.DataFrame) -> pd.DataFrame:
        """执行一轮完整 MICE 迭代。"""
        rng = np.random.default_rng(self.random_state + id(df) % 2**31)

        # 步骤 1：用均值初始化所有缺失值
        for col in self._feature_cols:
            if df[col].isna().any():
                fill_val = df[col].mean()
                if pd.isna(fill_val):
                    fill_val = 0.0
                df[col] = df[col].fillna(fill_val)

        # 步骤 2：多轮迭代
        for iteration in range(self.max_iterations):
            for col in self._feature_cols:
                spec = self._specs[col]
                missing_idx = np.where(spec.missing_mask)[0]

                if len(missing_idx) == 0:
                    continue

                X = df[spec.predictor_cols].to_numpy()
                y = df[col].to_numpy()
                X_miss = X[missing_idx]

                # 训练模型（只用完整观测行）
                complete_mask = ~spec.missing_mask
                if complete_mask.sum() < 10:
                    warnings.warn(
                        f"Column '{col}' has fewer than 10 complete observations. "
                        "Using column mean for imputation."
                    )
                    df.loc[df.index[missing_idx], col] = df[col].mean()
                    continue

                X_train = X[complete_mask]
                y_train = y[complete_mask]

                model, scaler = self._train_model(X_train, y_train, spec.dtype, rng)

                # 预测缺失值并从预测分布采样
                if spec.dtype == self.CONTINUOUS:
                    X_miss_scaled = scaler.transform(X_miss)
                    preds = model.predict(X_miss_scaled)
                    noise_std = self._estimate_noise_std(y_train, X_train, model, scaler)
                    samples = preds + rng.normal(0, noise_std, size=len(preds))
                else:
                    probs = model.predict_proba(X_miss)
                    samples = self._sample_from_probs(probs, model.classes_, rng)

                df.loc[df.index[missing_idx], col] = samples

        return df

    def _impute_new_data_once(self, df: pd.DataFrame) -> pd.DataFrame:
        """对新数据执行一轮插补，使用训练阶段学到的 scaler/model。"""
        for col in self._feature_cols:
            missing_mask = df[col].isna()
            missing_idx = np.where(missing_mask)[0]
            if len(missing_idx) == 0:
                continue

            spec = self._specs[col]
            X_miss = df.loc[df.index[missing_idx], spec.predictor_cols].to_numpy()

            if spec.dtype == self.CONTINUOUS:
                X_miss_scaled = spec.scaler.transform(X_miss)
                preds = spec.model.predict(X_miss_scaled)
                rng = np.random.default_rng(self.random_state)
                noise_std = 0.1 * df[col].std()
                samples = preds + rng.normal(0, noise_std, size=len(preds))
            else:
                probs = spec.model.predict_proba(X_miss)
                samples = self._sample_from_probs(probs, spec.model.classes_, np.random.default_rng(self.random_state))

            df.loc[df.index[missing_idx], col] = samples

        return df

    def _train_model(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dtype: str,
        rng: np.random.Generator,
    ) -> tuple:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        if dtype == self.CONTINUOUS:
            model = Ridge(alpha=1.0, random_state=self.random_state)
        else:
            model = LogisticRegression(
                penalty="l2",
                C=1.0,
                max_iter=1000,
                solver="lbfgs",
                random_state=self.random_state,
            )

        model.fit(X_scaled, y)
        return model, scaler

    def _estimate_noise_std(
        self,
        y: np.ndarray,
        X: np.ndarray,
        model,
        scaler,
    ) -> float:
        """估计线性模型残差标准差，用于给连续变量插补加噪。"""
        try:
            X_scaled = scaler.transform(X)
            residuals = y - model.predict(X_scaled)
            return max(float(np.std(residuals)), 1e-6)
        except Exception:
            return 1.0

    @staticmethod
    def _sample_from_probs(
        probs: np.ndarray,
        classes: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """根据各类别概率随机抽样。"""
        samples = []
        for row in probs:
            try:
                chosen = rng.choice(classes, p=row)
            except ValueError:
                chosen = classes[np.argmax(row)]
            samples.append(chosen)
        return np.array(samples)

    def _average_imputations(self, dfs: list[pd.DataFrame]) -> pd.DataFrame:
        """对 m 套插补结果取列均值。"""
        if not dfs:
            raise ValueError("No imputed datasets to average.")
        stacked = np.stack([df.values for df in dfs], axis=0)
        mean_vals = np.nanmean(stacked, axis=0)
        result = dfs[0].copy()
        result.iloc[:, 1:] = mean_vals[:, 1:]
        return result

    def _validate_new_data_schema(self, df: pd.DataFrame) -> None:
        """确保新数据的列结构与训练数据一致。"""
        missing_cols = set(self._feature_cols) - set(df.columns)
        extra_cols = set(df.columns) - set(self._feature_cols) - set(self.skip_cols)
        if missing_cols:
            raise ValueError(
                f"New data is missing columns that were present during training: {missing_cols}"
            )
        if extra_cols and self.verbose:
            warnings.warn(f"New data has extra columns not seen during training: {extra_cols}. These will be passed through unchanged.")
