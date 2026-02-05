import pickle
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


class HybridForecaster:
    def _walk_forward_validation(
        self, X, y, models, n_splits=5, model_name=""
    ):
        n_samples = len(X)
        min_train_size = int(n_samples * 0.5)
        fold_size = (n_samples - min_train_size) // n_splits

        cv_results = {
            name: {"mae": [], "rmse": [], "r2": []} for name in models.keys()
        }

        print(f"  Performing {n_splits}-fold walk-forward CV...")

        for fold in range(n_splits):
            train_end = min_train_size + fold * fold_size
            test_end = min(train_end + fold_size, n_samples)

            X_train_fold = X.iloc[:train_end]
            y_train_fold = y.iloc[:train_end]
            X_test_fold = X.iloc[train_end:test_end]
            y_test_fold = y.iloc[train_end:test_end]

            if len(X_test_fold) == 0:
                continue

            scaler_fold = StandardScaler()
            X_train_scaled = scaler_fold.fit_transform(X_train_fold)
            X_test_scaled = scaler_fold.transform(X_test_fold)

            for name, model in models.items():
                model_copy = model.__class__(**model.get_params())
                model_copy.fit(X_train_scaled, y_train_fold)
                y_pred = np.maximum(model_copy.predict(X_test_scaled), 0)

                cv_results[name]["mae"].append(
                    mean_absolute_error(y_test_fold, y_pred)
                )
                cv_results[name]["rmse"].append(
                    np.sqrt(mean_squared_error(y_test_fold, y_pred))
                )
                cv_results[name]["r2"].append(r2_score(y_test_fold, y_pred))

        return cv_results

    def __init__(self):
        self.short_term_model = None
        self.long_term_model = None
        self.short_term_scaler = None
        self.long_term_scaler = None
        self.short_term_features = None
        self.long_term_features = None
        self.historical_patterns = {}
        self.training_data = None
        self.max_training_date = None

        self.short_term_threshold_days = 7

    def _load_and_prepare_data(self, data_path):
        raw_data = pd.read_csv(data_path)
        raw_data["Call start"] = pd.to_datetime(raw_data["Start time"])
        raw_data["interval_start"] = raw_data["Call start"].dt.floor("30min")

        interval_counts = (
            raw_data.groupby("interval_start")
            .size()
            .reset_index(name="call_count")
        )

        full_range = pd.date_range(
            start=interval_counts["interval_start"].min(),
            end=interval_counts["interval_start"].max(),
            freq="30min",
        )
        full_df = pd.DataFrame({"interval_start": full_range})
        interval_counts = full_df.merge(
            interval_counts, on="interval_start", how="left"
        )
        interval_counts["call_count"] = interval_counts["call_count"].fillna(0)
        interval_counts = interval_counts.sort_values(
            "interval_start"
        ).reset_index(drop=True)

        return interval_counts

    def _create_base_features(self, df):
        df = df.copy()

        df["hour"] = df["interval_start"].dt.hour
        df["minute"] = df["interval_start"].dt.minute
        df["day_of_week"] = df["interval_start"].dt.dayofweek
        df["day_of_month"] = df["interval_start"].dt.day
        df["month"] = df["interval_start"].dt.month
        df["week_of_year"] = (
            df["interval_start"].dt.isocalendar().week.astype(int)
        )
        df["day_of_year"] = df["interval_start"].dt.dayofyear
        df["quarter"] = df["interval_start"].dt.quarter

        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_business_hours"] = (
            (df["hour"] >= 5) & (df["hour"] < 17) & (df["day_of_week"] < 5)
        ).astype(int)
        df["is_open"] = df["is_business_hours"]
        df["is_morning_peak"] = (
            (df["hour"] >= 9) & (df["hour"] < 12) & (df["day_of_week"] < 5)
        ).astype(int)
        df["is_afternoon_peak"] = (
            (df["hour"] >= 13) & (df["hour"] < 16) & (df["day_of_week"] < 5)
        ).astype(int)

        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        df["is_tax_season"] = ((df["month"] >= 1) & (df["month"] <= 4)).astype(
            int
        )
        df["is_tax_deadline"] = (
            (df["month"] == 4) & (df["day_of_month"] == 15)
        ).astype(int)
        df["is_tax_deadline_week"] = (
            (df["month"] == 4)
            & (df["day_of_month"] >= 10)
            & (df["day_of_month"] <= 17)
        ).astype(int)

        tax_deadline = df["interval_start"].apply(
            lambda x: datetime(x.year, 4, 15)
        )
        df["days_to_tax_deadline"] = (
            tax_deadline - df["interval_start"]
        ).dt.days
        df["days_to_tax_deadline"] = df["days_to_tax_deadline"].clip(-30, 120)

        us_holidays = [
            (1, 1),
            (1, 15),
            (2, 19),
            (5, 27),
            (7, 4),
            (9, 2),
            (10, 14),
            (11, 11),
            (11, 28),
            (12, 25),
        ]
        df["is_holiday"] = df.apply(
            lambda x: int((x["month"], x["day_of_month"]) in us_holidays),
            axis=1,
        )

        return df

    def _create_short_term_features(self, df):
        df = df.copy()

        for lag in [1, 2, 3, 4, 48, 96, 336]:
            df[f"lag_{lag}"] = df["call_count"].shift(lag)

        df["lag_same_time_yesterday"] = df["call_count"].shift(48)
        df["lag_same_time_last_week"] = df["call_count"].shift(336)

        for window in [4, 8, 12, 48]:
            df[f"rolling_mean_{window}"] = (
                df["call_count"]
                .shift(1)
                .rolling(window=window, min_periods=1)
                .mean()
            )
            df[f"rolling_std_{window}"] = (
                df["call_count"]
                .shift(1)
                .rolling(window=window, min_periods=1)
                .std()
            )
            df[f"rolling_max_{window}"] = (
                df["call_count"]
                .shift(1)
                .rolling(window=window, min_periods=1)
                .max()
            )

        df["ewm_mean_12"] = (
            df["call_count"].shift(1).ewm(span=12, adjust=False).mean()
        )
        df["hourly_trend"] = df["call_count"].shift(1).diff(1)
        df["daily_trend"] = df["call_count"].shift(1).diff(48)

        return df

    def _create_long_term_features(self, df):
        df = df.copy()

        dow_hour_stats = (
            df.groupby(["day_of_week", "hour", "minute"])["call_count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        dow_hour_stats.columns = [
            "day_of_week",
            "hour",
            "minute",
            "hist_dow_hour_mean",
            "hist_dow_hour_std",
        ]
        df = df.merge(
            dow_hour_stats, on=["day_of_week", "hour", "minute"], how="left"
        )

        month_dow_hour_stats = (
            df.groupby(["month", "day_of_week", "hour"])["call_count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        month_dow_hour_stats.columns = [
            "month",
            "day_of_week",
            "hour",
            "hist_month_dow_hour_mean",
            "hist_month_dow_hour_std",
        ]
        df = df.merge(
            month_dow_hour_stats,
            on=["month", "day_of_week", "hour"],
            how="left",
        )

        month_stats = (
            df.groupby("month")["call_count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        month_stats.columns = ["month", "hist_month_mean", "hist_month_std"]
        df = df.merge(month_stats, on="month", how="left")

        dow_stats = (
            df.groupby("day_of_week")["call_count"].agg(["mean"]).reset_index()
        )
        dow_stats.columns = ["day_of_week", "hist_dow_mean"]
        df = df.merge(dow_stats, on="day_of_week", how="left")

        hour_stats = (
            df.groupby("hour")["call_count"].agg(["mean"]).reset_index()
        )
        hour_stats.columns = ["hour", "hist_hour_mean"]
        df = df.merge(hour_stats, on="hour", how="left")

        for window in [336, 672]:
            df[f"rolling_mean_{window}"] = (
                df["call_count"]
                .shift(1)
                .rolling(window=window, min_periods=1)
                .mean()
            )
            df[f"rolling_std_{window}"] = (
                df["call_count"]
                .shift(1)
                .rolling(window=window, min_periods=1)
                .std()
            )

        return df

    def _compute_historical_patterns(self, df):
        self.historical_patterns = {
            "month_dow_hour_minute": df.groupby(
                ["month", "day_of_week", "hour", "minute"]
            )["call_count"]
            .agg(["mean", "std", "median"])
            .to_dict(),
            "dow_hour_minute": df.groupby(["day_of_week", "hour", "minute"])[
                "call_count"
            ]
            .agg(["mean", "std"])
            .to_dict(),
            "month_dow": df.groupby(["month", "day_of_week"])["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "month_hour": df.groupby(["month", "hour"])["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "month": df.groupby("month")["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "dow": df.groupby("day_of_week")["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "hour": df.groupby("hour")["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "overall_mean": df["call_count"].mean(),
            "overall_std": df["call_count"].std(),
        }

    def train(self, data_path):
        print("=" * 70)
        print("TRAINING HYBRID FORECASTER")
        print("=" * 70)

        print("\nLoading and preparing data...")
        interval_counts = self._load_and_prepare_data(data_path)
        self.max_training_date = interval_counts["interval_start"].max()

        print("Creating base features...")
        df_base = self._create_base_features(interval_counts)

        print("Computing historical patterns...")
        self._compute_historical_patterns(df_base)

        self.training_data = df_base.copy()

        print("\n" + "-" * 70)
        print("Training SHORT-TERM model (for predictions < 1 week ahead)")
        print("-" * 70)

        df_short = self._create_short_term_features(df_base.copy())

        self.short_term_features = [
            "hour",
            "day_of_week",
            "month",
            "is_open",
            "is_business_hours",
            "is_morning_peak",
            "is_afternoon_peak",
            "is_tax_season",
            "is_tax_deadline",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_4",
            "lag_48",
            "lag_336",
            "lag_same_time_yesterday",
            "lag_same_time_last_week",
            "rolling_mean_4",
            "rolling_std_4",
            "rolling_max_4",
            "rolling_mean_8",
            "rolling_mean_48",
            "ewm_mean_12",
            "hourly_trend",
            "daily_trend",
        ]

        self.short_term_features = [
            f for f in self.short_term_features if f in df_short.columns
        ]

        df_short_clean = df_short.dropna(
            subset=self.short_term_features + ["call_count"]
        )
        X_short = df_short_clean[self.short_term_features]
        y_short = df_short_clean["call_count"]

        short_cv_results = self._walk_forward_validation(
            X_short,
            y_short,
            {
                "gb": GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=42,
                ),
                "rf": RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=42, n_jobs=1
                ),
                "ridge": Ridge(alpha=1.0),
            },
            n_splits=5,
            model_name="Short-term",
        )

        split_idx = int(len(X_short) * 0.8)
        X_train, X_test = X_short.iloc[:split_idx], X_short.iloc[split_idx:]
        y_train, y_test = y_short.iloc[:split_idx], y_short.iloc[split_idx:]

        train_dates_short = df_short_clean.iloc[:split_idx]["interval_start"]
        test_dates_short = df_short_clean.iloc[split_idx:]["interval_start"]
        print("  Data Split:")
        print(
            f"    Training: {train_dates_short.min().strftime('%Y-%m-%d')} to {train_dates_short.max().strftime('%Y-%m-%d')} ({len(X_train):,} samples)"
        )
        print(
            f"    Holdout:  {test_dates_short.min().strftime('%Y-%m-%d')} to {test_dates_short.max().strftime('%Y-%m-%d')} ({len(X_test):,} samples)"
        )

        self.short_term_scaler = StandardScaler()
        X_train_scaled = self.short_term_scaler.fit_transform(X_train)
        X_test_scaled = self.short_term_scaler.transform(X_test)

        models = [
            (
                "gb",
                GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=42,
                ),
            ),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=42, n_jobs=1
                ),
            ),
            ("ridge", Ridge(alpha=1.0)),
        ]

        for name, model in models:
            model.fit(X_train_scaled, y_train)

        self.short_term_model = VotingRegressor(models)
        self.short_term_model.fit(X_train_scaled, y_train)

        y_pred = np.maximum(self.short_term_model.predict(X_test_scaled), 0)
        short_mae = mean_absolute_error(y_test, y_pred)
        short_cv_mae = np.mean(
            [np.mean(v["mae"]) for v in short_cv_results.values()]
        )
        short_cv_std = np.mean(
            [np.std(v["mae"]) for v in short_cv_results.values()]
        )

        print(f"  Features: {len(self.short_term_features)}")
        print(f"  Holdout MAE: {short_mae:.4f}")
        print(f"  CV MAE: {short_cv_mae:.4f} ± {short_cv_std:.4f}")

        print("\n" + "-" * 70)
        print("Training LONG-TERM model (for predictions >= 1 week ahead)")
        print("-" * 70)

        df_long = self._create_long_term_features(df_base.copy())

        self.long_term_features = [
            "hour",
            "day_of_week",
            "month",
            "day_of_month",
            "quarter",
            "is_open",
            "is_business_hours",
            "is_morning_peak",
            "is_afternoon_peak",
            "is_tax_season",
            "is_tax_deadline",
            "is_tax_deadline_week",
            "days_to_tax_deadline",
            "is_holiday",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "hist_dow_hour_mean",
            "hist_dow_hour_std",
            "hist_month_dow_hour_mean",
            "hist_month_dow_hour_std",
            "hist_month_mean",
            "hist_month_std",
            "hist_dow_mean",
            "hist_hour_mean",
            "rolling_mean_336",
            "rolling_std_336",
        ]

        self.long_term_features = [
            f for f in self.long_term_features if f in df_long.columns
        ]

        df_long_clean = df_long.dropna(
            subset=self.long_term_features + ["call_count"]
        )
        X_long = df_long_clean[self.long_term_features]
        y_long = df_long_clean["call_count"]

        long_cv_results = self._walk_forward_validation(
            X_long,
            y_long,
            {
                "gb": GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=42,
                ),
                "rf": RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=42, n_jobs=1
                ),
                "ridge": Ridge(alpha=1.0),
            },
            n_splits=5,
            model_name="Long-term",
        )

        split_idx = int(len(X_long) * 0.8)
        X_train, X_test = X_long.iloc[:split_idx], X_long.iloc[split_idx:]
        y_train, y_test = y_long.iloc[:split_idx], y_long.iloc[split_idx:]

        train_dates_long = df_long_clean.iloc[:split_idx]["interval_start"]
        test_dates_long = df_long_clean.iloc[split_idx:]["interval_start"]
        print("  Data Split:")
        print(
            f"    Training: {train_dates_long.min().strftime('%Y-%m-%d')} to {train_dates_long.max().strftime('%Y-%m-%d')} ({len(X_train):,} samples)"
        )
        print(
            f"    Holdout:  {test_dates_long.min().strftime('%Y-%m-%d')} to {test_dates_long.max().strftime('%Y-%m-%d')} ({len(X_test):,} samples)"
        )

        self.long_term_scaler = StandardScaler()
        X_train_scaled = self.long_term_scaler.fit_transform(X_train)
        X_test_scaled = self.long_term_scaler.transform(X_test)

        models = [
            (
                "gb",
                GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=42,
                ),
            ),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=100, max_depth=10, random_state=42, n_jobs=1
                ),
            ),
            ("ridge", Ridge(alpha=1.0)),
        ]

        for name, model in models:
            model.fit(X_train_scaled, y_train)

        self.long_term_model = VotingRegressor(models)
        self.long_term_model.fit(X_train_scaled, y_train)

        y_pred = np.maximum(self.long_term_model.predict(X_test_scaled), 0)
        long_mae = mean_absolute_error(y_test, y_pred)
        long_cv_mae = np.mean(
            [np.mean(v["mae"]) for v in long_cv_results.values()]
        )
        long_cv_std = np.mean(
            [np.std(v["mae"]) for v in long_cv_results.values()]
        )

        print(f"  Features: {len(self.long_term_features)}")
        print(f"  Holdout MAE: {long_mae:.4f}")
        print(f"  CV MAE: {long_cv_mae:.4f} ± {long_cv_std:.4f}")

        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"\nShort-term model: {len(self.short_term_features)} features")
        print(
            f"  Holdout MAE: {short_mae:.4f}, CV MAE: {short_cv_mae:.4f} ± {short_cv_std:.4f}"
        )
        print(f"Long-term model:  {len(self.long_term_features)} features")
        print(
            f"  Holdout MAE: {long_mae:.4f}, CV MAE: {long_cv_mae:.4f} ± {long_cv_std:.4f}"
        )

    def _get_historical_value(self, target_dt):
        month = target_dt.month
        dow = target_dt.weekday()
        hour = target_dt.hour
        minute = target_dt.minute

        key = (month, dow, hour, minute)
        if key in self.historical_patterns["month_dow_hour_minute"]["mean"]:
            return (
                self.historical_patterns["month_dow_hour_minute"]["mean"][key],
                self.historical_patterns["month_dow_hour_minute"]["std"].get(
                    key, 1
                ),
            )

        key = (dow, hour, minute)
        if key in self.historical_patterns["dow_hour_minute"]["mean"]:
            return (
                self.historical_patterns["dow_hour_minute"]["mean"][key],
                self.historical_patterns["dow_hour_minute"]["std"].get(key, 1),
            )

        return (
            self.historical_patterns["overall_mean"],
            self.historical_patterns["overall_std"],
        )

    def _get_base_features_for_prediction(self, target_dt):
        features = {}

        features["hour"] = target_dt.hour
        features["minute"] = target_dt.minute
        features["day_of_week"] = target_dt.weekday()
        features["day_of_month"] = target_dt.day
        features["month"] = target_dt.month
        features["week_of_year"] = target_dt.isocalendar()[1]
        features["day_of_year"] = target_dt.timetuple().tm_yday
        features["quarter"] = (target_dt.month - 1) // 3 + 1

        features["is_weekend"] = int(features["day_of_week"] >= 5)
        features["is_business_hours"] = int(
            (5 <= features["hour"] < 17) and features["day_of_week"] < 5
        )
        features["is_open"] = features["is_business_hours"]
        features["is_morning_peak"] = int(
            (9 <= features["hour"] < 12) and features["day_of_week"] < 5
        )
        features["is_afternoon_peak"] = int(
            (13 <= features["hour"] < 16) and features["day_of_week"] < 5
        )

        features["hour_sin"] = np.sin(2 * np.pi * features["hour"] / 24)
        features["hour_cos"] = np.cos(2 * np.pi * features["hour"] / 24)
        features["dow_sin"] = np.sin(2 * np.pi * features["day_of_week"] / 7)
        features["dow_cos"] = np.cos(2 * np.pi * features["day_of_week"] / 7)
        features["month_sin"] = np.sin(2 * np.pi * features["month"] / 12)
        features["month_cos"] = np.cos(2 * np.pi * features["month"] / 12)

        features["is_tax_season"] = int(1 <= features["month"] <= 4)
        features["is_tax_deadline"] = int(
            features["month"] == 4 and features["day_of_month"] == 15
        )
        features["is_tax_deadline_week"] = int(
            features["month"] == 4 and 10 <= features["day_of_month"] <= 17
        )

        tax_deadline = datetime(target_dt.year, 4, 15)
        features["days_to_tax_deadline"] = max(
            -30, min(120, (tax_deadline - target_dt).days)
        )

        us_holidays = [
            (1, 1),
            (1, 15),
            (2, 19),
            (5, 27),
            (7, 4),
            (9, 2),
            (10, 14),
            (11, 11),
            (11, 28),
            (12, 25),
        ]
        features["is_holiday"] = int(
            (features["month"], features["day_of_month"]) in us_holidays
        )

        return features

    def predict(self, target_datetime, reference_date=None):
        if isinstance(target_datetime, str):
            target_datetime = pd.to_datetime(target_datetime)

        if reference_date is None:
            reference_date = self.max_training_date

        days_ahead = (target_datetime - reference_date).days

        base_features = self._get_base_features_for_prediction(target_datetime)

        if not base_features["is_open"]:
            return 0

        hist_mean, hist_std = self._get_historical_value(target_datetime)

        if days_ahead < self.short_term_threshold_days:
            features = base_features.copy()

            for lag in [1, 2, 3, 4, 48, 96, 336]:
                features[f"lag_{lag}"] = hist_mean
            features["lag_same_time_yesterday"] = hist_mean
            features["lag_same_time_last_week"] = hist_mean

            for window in [4, 8, 12, 48]:
                features[f"rolling_mean_{window}"] = hist_mean
                features[f"rolling_std_{window}"] = (
                    hist_std if hist_std > 0 else 1
                )
                features[f"rolling_max_{window}"] = hist_mean * 1.3

            features["ewm_mean_12"] = hist_mean
            features["hourly_trend"] = 0
            features["daily_trend"] = 0

            X = pd.DataFrame([features])[self.short_term_features]
            X = X.fillna(0)
            X_scaled = self.short_term_scaler.transform(X)
            prediction = self.short_term_model.predict(X_scaled)[0]

        else:
            features = base_features.copy()

            features["hist_dow_hour_mean"] = hist_mean
            features["hist_dow_hour_std"] = hist_std
            features["hist_month_dow_hour_mean"] = hist_mean
            features["hist_month_dow_hour_std"] = hist_std

            month_key = features["month"]
            if month_key in self.historical_patterns["month"]["mean"]:
                features["hist_month_mean"] = self.historical_patterns[
                    "month"
                ]["mean"][month_key]
                features["hist_month_std"] = self.historical_patterns["month"][
                    "std"
                ].get(month_key, 1)
            else:
                features["hist_month_mean"] = self.historical_patterns[
                    "overall_mean"
                ]
                features["hist_month_std"] = self.historical_patterns[
                    "overall_std"
                ]

            dow_key = features["day_of_week"]
            if dow_key in self.historical_patterns["dow"]["mean"]:
                features["hist_dow_mean"] = self.historical_patterns["dow"][
                    "mean"
                ][dow_key]
            else:
                features["hist_dow_mean"] = hist_mean

            hour_key = features["hour"]
            if hour_key in self.historical_patterns["hour"]["mean"]:
                features["hist_hour_mean"] = self.historical_patterns["hour"][
                    "mean"
                ][hour_key]
            else:
                features["hist_hour_mean"] = hist_mean

            for window in [336, 672]:
                features[f"rolling_mean_{window}"] = hist_mean
                features[f"rolling_std_{window}"] = hist_std

            X = pd.DataFrame([features])[self.long_term_features]
            X = X.fillna(0)
            X_scaled = self.long_term_scaler.transform(X)
            prediction = self.long_term_model.predict(X_scaled)[0]

        return max(0, int(round(prediction)))

    def predict_day(self, target_date, reference_date=None):
        if isinstance(target_date, str):
            target_date = pd.to_datetime(target_date).date()

        results = []
        current = datetime.combine(target_date, datetime.min.time())

        if reference_date is None:
            reference_date = self.max_training_date

        days_ahead = (pd.Timestamp(target_date) - reference_date).days
        model_used = (
            "short-term"
            if days_ahead < self.short_term_threshold_days
            else "long-term"
        )

        for _ in range(48):
            prediction = self.predict(current, reference_date)
            results.append(
                {
                    "interval_start": current,
                    "predicted_calls": prediction,
                    "model_used": model_used,
                }
            )
            current += timedelta(minutes=30)

        return pd.DataFrame(results)

    def save_model(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(
                {
                    "short_term_model": self.short_term_model,
                    "long_term_model": self.long_term_model,
                    "short_term_scaler": self.short_term_scaler,
                    "long_term_scaler": self.long_term_scaler,
                    "short_term_features": self.short_term_features,
                    "long_term_features": self.long_term_features,
                    "historical_patterns": self.historical_patterns,
                    "max_training_date": self.max_training_date,
                    "short_term_threshold_days": self.short_term_threshold_days,
                },
                f,
            )
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        self.short_term_model = data["short_term_model"]
        self.long_term_model = data["long_term_model"]
        self.short_term_scaler = data["short_term_scaler"]
        self.long_term_scaler = data["long_term_scaler"]
        self.short_term_features = data["short_term_features"]
        self.long_term_features = data["long_term_features"]
        self.historical_patterns = data["historical_patterns"]
        self.max_training_date = data["max_training_date"]
        self.short_term_threshold_days = data.get(
            "short_term_threshold_days", 7
        )
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    forecaster = HybridForecaster()
    forecaster.train("mock_intuit_2year_data.csv")

    print("\n" + "=" * 70)
    print("TESTING PREDICTIONS")
    print("=" * 70)

    test_dates = [
        ("2026-02-02 10:00", "Tomorrow (short-term)"),
        ("2026-02-08 10:00", "1 week (long-term)"),
        ("2026-03-15 10:00", "1.5 months (long-term)"),
        ("2026-04-15 10:00", "Tax deadline (long-term)"),
    ]

    for date_str, description in test_dates:
        pred = forecaster.predict(date_str)
        print(f"{description}: {pred} calls predicted for {date_str}")

    forecaster.save_model("hybrid_forecast_model.pkl")
