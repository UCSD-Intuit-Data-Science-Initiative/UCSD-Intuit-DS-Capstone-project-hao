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


class MultiHorizonForecaster:
    HORIZONS = {
        "immediate": {"days": 1, "description": "1 day ahead"},
        "short": {"days": 7, "description": "1 week ahead"},
        "medium": {"days": 30, "description": "1 month ahead"},
        "long": {"days": 365, "description": "1 year ahead"},
    }

    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_sets = {}
        self.training_data = None
        self.historical_patterns = {}

    def _get_horizon_features(self, horizon_name):
        base_features = [
            "hour",
            "day_of_week",
            "month",
            "day_of_month",
            "is_open",
            "is_business_hours",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "is_tax_season",
            "is_tax_deadline",
            "is_tax_deadline_week",
            "days_to_tax_deadline",
            "is_holiday",
            "is_tax_important",
        ]

        if horizon_name == "immediate":
            return base_features + [
                "lag_1",
                "lag_2",
                "lag_3",
                "lag_4",
                "lag_48",
                "lag_same_time_yesterday",
                "rolling_mean_4",
                "rolling_std_4",
                "rolling_max_4",
                "rolling_min_4",
                "rolling_mean_8",
                "rolling_std_8",
                "ewm_mean_12",
                "hourly_trend",
                "daily_trend",
            ]

        elif horizon_name == "short":
            return base_features + [
                "lag_336",
                "lag_same_time_last_week",
                "lag_672",
                "rolling_mean_48",
                "rolling_std_48",
                "rolling_mean_336",
                "rolling_std_336",
                "weekly_avg_same_hour",
                "weekly_std_same_hour",
                "dow_hour_avg",
                "dow_hour_std",
            ]

        elif horizon_name == "medium":
            return base_features + [
                "monthly_avg_same_dow_hour",
                "monthly_std_same_dow_hour",
                "rolling_mean_336",
                "rolling_std_336",
                "historical_month_avg",
                "historical_month_std",
                "historical_dow_avg",
                "historical_hour_avg",
            ]

        elif horizon_name == "long":
            return base_features + [
                "historical_month_dow_hour_avg",
                "historical_month_dow_hour_std",
                "historical_month_avg",
                "historical_month_std",
                "yearly_seasonality",
                "tax_season_historical_avg",
            ]

        return base_features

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

        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_business_hours"] = (
            (df["hour"] >= 5) & (df["hour"] < 17) & (df["day_of_week"] < 5)
        ).astype(int)
        df["is_open"] = df["is_business_hours"]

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

        tax_important_dates = [
            (1, 15),
            (1, 31),
            (3, 15),
            (4, 15),
            (4, 18),
            (6, 15),
            (9, 15),
            (10, 15),
        ]
        df["is_tax_important"] = df.apply(
            lambda x: int(
                (x["month"], x["day_of_month"]) in tax_important_dates
            ),
            axis=1,
        )

        return df

    def _create_immediate_features(self, df):
        df = df.copy()

        for lag in [1, 2, 3, 4, 48, 96, 336, 672]:
            df[f"lag_{lag}"] = df["call_count"].shift(lag)

        df["lag_same_time_yesterday"] = df["call_count"].shift(48)
        df["lag_same_time_last_week"] = df["call_count"].shift(336)

        for window in [4, 8, 12, 48, 336]:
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
            df[f"rolling_min_{window}"] = (
                df["call_count"]
                .shift(1)
                .rolling(window=window, min_periods=1)
                .min()
            )

        df["ewm_mean_12"] = (
            df["call_count"].shift(1).ewm(span=12, adjust=False).mean()
        )
        df["hourly_trend"] = df["call_count"].shift(1).diff(1)
        df["daily_trend"] = df["call_count"].shift(1).diff(48)

        return df

    def _create_weekly_features(self, df):
        df = df.copy()

        weekly_stats = (
            df.groupby(["day_of_week", "hour", "minute"])["call_count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        weekly_stats.columns = [
            "day_of_week",
            "hour",
            "minute",
            "weekly_avg_same_hour",
            "weekly_std_same_hour",
        ]
        df = df.merge(
            weekly_stats, on=["day_of_week", "hour", "minute"], how="left"
        )

        dow_hour_stats = (
            df.groupby(["day_of_week", "hour"])["call_count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        dow_hour_stats.columns = [
            "day_of_week",
            "hour",
            "dow_hour_avg",
            "dow_hour_std",
        ]
        df = df.merge(dow_hour_stats, on=["day_of_week", "hour"], how="left")

        for lag in [336, 672]:
            if f"lag_{lag}" not in df.columns:
                df[f"lag_{lag}"] = df["call_count"].shift(lag)

        if "lag_same_time_last_week" not in df.columns:
            df["lag_same_time_last_week"] = df["call_count"].shift(336)

        for window in [48, 336]:
            if f"rolling_mean_{window}" not in df.columns:
                df[f"rolling_mean_{window}"] = (
                    df["call_count"]
                    .shift(1)
                    .rolling(window=window, min_periods=1)
                    .mean()
                )
            if f"rolling_std_{window}" not in df.columns:
                df[f"rolling_std_{window}"] = (
                    df["call_count"]
                    .shift(1)
                    .rolling(window=window, min_periods=1)
                    .std()
                )

        return df

    def _create_monthly_features(self, df):
        df = df.copy()

        monthly_dow_hour_stats = (
            df.groupby(["month", "day_of_week", "hour"])["call_count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        monthly_dow_hour_stats.columns = [
            "month",
            "day_of_week",
            "hour",
            "monthly_avg_same_dow_hour",
            "monthly_std_same_dow_hour",
        ]
        df = df.merge(
            monthly_dow_hour_stats,
            on=["month", "day_of_week", "hour"],
            how="left",
        )

        month_stats = (
            df.groupby("month")["call_count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        month_stats.columns = [
            "month",
            "historical_month_avg",
            "historical_month_std",
        ]
        df = df.merge(month_stats, on="month", how="left")

        dow_stats = (
            df.groupby("day_of_week")["call_count"].agg(["mean"]).reset_index()
        )
        dow_stats.columns = ["day_of_week", "historical_dow_avg"]
        df = df.merge(dow_stats, on="day_of_week", how="left")

        hour_stats = (
            df.groupby("hour")["call_count"].agg(["mean"]).reset_index()
        )
        hour_stats.columns = ["hour", "historical_hour_avg"]
        df = df.merge(hour_stats, on="hour", how="left")

        for window in [336]:
            if f"rolling_mean_{window}" not in df.columns:
                df[f"rolling_mean_{window}"] = (
                    df["call_count"]
                    .shift(1)
                    .rolling(window=window, min_periods=1)
                    .mean()
                )
            if f"rolling_std_{window}" not in df.columns:
                df[f"rolling_std_{window}"] = (
                    df["call_count"]
                    .shift(1)
                    .rolling(window=window, min_periods=1)
                    .std()
                )

        return df

    def _create_yearly_features(self, df):
        df = df.copy()

        yearly_stats = (
            df.groupby(["month", "day_of_week", "hour"])["call_count"]
            .agg(["mean", "std"])
            .reset_index()
        )
        yearly_stats.columns = [
            "month",
            "day_of_week",
            "hour",
            "historical_month_dow_hour_avg",
            "historical_month_dow_hour_std",
        ]
        df = df.merge(
            yearly_stats, on=["month", "day_of_week", "hour"], how="left"
        )

        if "historical_month_avg" not in df.columns:
            month_stats = (
                df.groupby("month")["call_count"]
                .agg(["mean", "std"])
                .reset_index()
            )
            month_stats.columns = [
                "month",
                "historical_month_avg",
                "historical_month_std",
            ]
            df = df.merge(month_stats, on="month", how="left")

        df["yearly_seasonality"] = np.sin(2 * np.pi * df["day_of_year"] / 365)

        tax_season_data = df[df["is_tax_season"] == 1]
        if len(tax_season_data) > 0:
            tax_avg = (
                tax_season_data.groupby(["day_of_week", "hour"])["call_count"]
                .mean()
                .reset_index()
            )
            tax_avg.columns = [
                "day_of_week",
                "hour",
                "tax_season_historical_avg",
            ]
            df = df.merge(tax_avg, on=["day_of_week", "hour"], how="left")
            df["tax_season_historical_avg"] = df[
                "tax_season_historical_avg"
            ].fillna(df["call_count"].mean())
        else:
            df["tax_season_historical_avg"] = df["call_count"].mean()

        return df

    def _prepare_training_data(self, data_path):
        print("Loading and preparing data...")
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

    def _compute_historical_patterns(self, df):
        print("Computing historical patterns for long-horizon predictions...")

        self.historical_patterns = {
            "monthly_dow_hour": df.groupby(
                ["month", "day_of_week", "hour", "minute"]
            )["call_count"]
            .agg(["mean", "std", "median"])
            .to_dict(),
            "monthly_dow": df.groupby(["month", "day_of_week"])["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "monthly_hour": df.groupby(["month", "hour"])["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "dow_hour": df.groupby(["day_of_week", "hour", "minute"])[
                "call_count"
            ]
            .agg(["mean", "std"])
            .to_dict(),
            "month": df.groupby("month")["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "overall_mean": df["call_count"].mean(),
            "overall_std": df["call_count"].std(),
        }

    def train(self, data_path):
        interval_counts = self._prepare_training_data(data_path)

        df_base = self._create_base_features(interval_counts)

        self._compute_historical_patterns(df_base)

        self.training_data = df_base.copy()

        print("\n" + "=" * 80)
        print("TRAINING HORIZON-SPECIFIC MODELS")
        print("=" * 80)

        for horizon_name, horizon_info in self.HORIZONS.items():
            print(
                f"\n--- Training {horizon_name.upper()} model ({horizon_info['description']}) ---"
            )

            if horizon_name == "immediate":
                df = self._create_immediate_features(df_base.copy())
            elif horizon_name == "short":
                df = self._create_immediate_features(df_base.copy())
                df = self._create_weekly_features(df)
            elif horizon_name == "medium":
                df = self._create_immediate_features(df_base.copy())
                df = self._create_weekly_features(df)
                df = self._create_monthly_features(df)
            elif horizon_name == "long":
                df = self._create_immediate_features(df_base.copy())
                df = self._create_weekly_features(df)
                df = self._create_monthly_features(df)
                df = self._create_yearly_features(df)

            desired_features = self._get_horizon_features(horizon_name)
            available_features = [
                f for f in desired_features if f in df.columns
            ]

            print(f"  Using {len(available_features)} features")

            df_clean = df.dropna(subset=available_features + ["call_count"])

            if len(df_clean) < 100:
                print(f"  WARNING: Not enough data for {horizon_name} model")
                continue

            X = df_clean[available_features]
            y = df_clean["call_count"]

            horizon_days = horizon_info["days"]
            intervals_per_day = 24
            test_size = min(
                horizon_days * intervals_per_day * 2, int(len(X) * 0.2)
            )
            split_idx = len(X) - test_size

            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            models = {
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
            }

            best_mae = float("inf")

            for name, model in models.items():
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_pred = np.maximum(y_pred, 0)
                mae = mean_absolute_error(y_test, y_pred)

                if mae < best_mae:
                    best_mae = mae

            ensemble = VotingRegressor(
                [
                    ("gb", models["gb"]),
                    ("rf", models["rf"]),
                    ("ridge", models["ridge"]),
                ]
            )
            ensemble.fit(X_train_scaled, y_train)

            self.models[horizon_name] = ensemble
            self.scalers[horizon_name] = scaler
            self.feature_sets[horizon_name] = available_features

            y_pred = ensemble.predict(X_test_scaled)
            y_pred = np.maximum(y_pred, 0)

            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)

            print(f"  Test MAE: {mae:.4f}")
            print(f"  Test RMSE: {rmse:.4f}")
            print(f"  Test R²: {r2:.4f}")

        print("\n" + "=" * 80)
        print("TRAINING COMPLETE")
        print("=" * 80)

    def _select_horizon(self, prediction_date, reference_date=None):
        if reference_date is None:
            reference_date = self.training_data["interval_start"].max()

        days_ahead = (prediction_date - reference_date).days

        if days_ahead <= 1:
            return "immediate"
        elif days_ahead <= 7:
            return "short"
        elif days_ahead <= 30:
            return "medium"
        else:
            return "long"

    def _get_features_for_prediction(self, target_dt, horizon_name):
        features = {}

        features["hour"] = target_dt.hour
        features["minute"] = target_dt.minute
        features["day_of_week"] = target_dt.weekday()
        features["day_of_month"] = target_dt.day
        features["month"] = target_dt.month
        features["week_of_year"] = target_dt.isocalendar()[1]
        features["day_of_year"] = target_dt.timetuple().tm_yday

        features["is_weekend"] = int(features["day_of_week"] >= 5)
        features["is_business_hours"] = int(
            (5 <= features["hour"] < 17) and features["day_of_week"] < 5
        )
        features["is_open"] = features["is_business_hours"]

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

        tax_important_dates = [
            (1, 15),
            (1, 31),
            (3, 15),
            (4, 15),
            (4, 18),
            (6, 15),
            (9, 15),
            (10, 15),
        ]
        features["is_tax_important"] = int(
            (features["month"], features["day_of_month"])
            in tax_important_dates
        )

        key = (
            features["month"],
            features["day_of_week"],
            features["hour"],
            features["minute"],
        )
        patterns = self.historical_patterns

        if key in patterns["monthly_dow_hour"]["mean"]:
            hist_mean = patterns["monthly_dow_hour"]["mean"][key]
            hist_std = patterns["monthly_dow_hour"]["std"].get(key, 0)
        else:
            key2 = (
                features["day_of_week"],
                features["hour"],
                features["minute"],
            )
            if key2 in patterns["dow_hour"]["mean"]:
                hist_mean = patterns["dow_hour"]["mean"][key2]
                hist_std = patterns["dow_hour"]["std"].get(key2, 0)
            else:
                hist_mean = patterns["overall_mean"]
                hist_std = patterns["overall_std"]

        if horizon_name == "immediate":
            for lag in [1, 2, 3, 4, 48, 96, 336, 672]:
                features[f"lag_{lag}"] = hist_mean
            features["lag_same_time_yesterday"] = hist_mean
            features["lag_same_time_last_week"] = hist_mean

            for window in [4, 8, 12, 48, 336]:
                features[f"rolling_mean_{window}"] = hist_mean
                features[f"rolling_std_{window}"] = (
                    hist_std if hist_std > 0 else 1
                )
                features[f"rolling_max_{window}"] = hist_mean * 1.5
                features[f"rolling_min_{window}"] = hist_mean * 0.5

            features["ewm_mean_12"] = hist_mean
            features["hourly_trend"] = 0
            features["daily_trend"] = 0

        if horizon_name in ["short", "medium", "long"]:
            features["weekly_avg_same_hour"] = hist_mean
            features["weekly_std_same_hour"] = hist_std
            features["dow_hour_avg"] = hist_mean
            features["dow_hour_std"] = hist_std

            for lag in [336, 672]:
                features[f"lag_{lag}"] = hist_mean
            features["lag_same_time_last_week"] = hist_mean

            for window in [48, 336]:
                features[f"rolling_mean_{window}"] = hist_mean
                features[f"rolling_std_{window}"] = hist_std

        if horizon_name in ["medium", "long"]:
            features["monthly_avg_same_dow_hour"] = hist_mean
            features["monthly_std_same_dow_hour"] = hist_std

            month_key = features["month"]
            if month_key in patterns["month"]["mean"]:
                features["historical_month_avg"] = patterns["month"]["mean"][
                    month_key
                ]
                features["historical_month_std"] = patterns["month"][
                    "std"
                ].get(month_key, 0)
            else:
                features["historical_month_avg"] = patterns["overall_mean"]
                features["historical_month_std"] = patterns["overall_std"]

            dow_key = (features["month"], features["day_of_week"])
            if dow_key in patterns["monthly_dow"]["mean"]:
                features["historical_dow_avg"] = patterns["monthly_dow"][
                    "mean"
                ][dow_key]
            else:
                features["historical_dow_avg"] = hist_mean

            hour_key = (features["month"], features["hour"])
            if hour_key in patterns["monthly_hour"]["mean"]:
                features["historical_hour_avg"] = patterns["monthly_hour"][
                    "mean"
                ][hour_key]
            else:
                features["historical_hour_avg"] = hist_mean

        if horizon_name == "long":
            features["historical_month_dow_hour_avg"] = hist_mean
            features["historical_month_dow_hour_std"] = hist_std
            features["yearly_seasonality"] = np.sin(
                2 * np.pi * features["day_of_year"] / 365
            )
            features["tax_season_historical_avg"] = hist_mean * (
                1.5 if features["is_tax_season"] else 1.0
            )

        return features

    def predict_single(self, target_datetime, horizon=None):
        if isinstance(target_datetime, str):
            target_datetime = pd.to_datetime(target_datetime)

        if horizon is None:
            horizon = self._select_horizon(target_datetime)

        if horizon not in self.models:
            print(
                f"Model for horizon '{horizon}' not available, using closest available."
            )
            available = list(self.models.keys())
            horizon = available[-1] if available else None
            if horizon is None:
                return 0

        features = self._get_features_for_prediction(target_datetime, horizon)

        feature_names = self.feature_sets[horizon]
        X = pd.DataFrame([features])[feature_names]
        X = X.fillna(0)

        X_scaled = self.scalers[horizon].transform(X)
        prediction = self.models[horizon].predict(X_scaled)[0]

        if not features["is_open"]:
            return 0

        return max(0, int(round(prediction)))

    def predict_day(self, target_date):
        if isinstance(target_date, str):
            target_date = pd.to_datetime(target_date).date()

        results = []
        current = datetime.combine(target_date, datetime.min.time())

        for _ in range(48):
            prediction = self.predict_single(current)
            results.append(
                {
                    "interval_start": current,
                    "predicted_calls": prediction,
                    "horizon_used": self._select_horizon(current),
                }
            )
            current += timedelta(minutes=30)

        return pd.DataFrame(results)

    def predict_combined(self, target_datetime, weights=None):
        if isinstance(target_datetime, str):
            target_datetime = pd.to_datetime(target_datetime)

        if weights is None:
            primary_horizon = self._select_horizon(target_datetime)
            if primary_horizon == "immediate":
                weights = {
                    "immediate": 0.7,
                    "short": 0.2,
                    "medium": 0.1,
                    "long": 0.0,
                }
            elif primary_horizon == "short":
                weights = {
                    "immediate": 0.2,
                    "short": 0.5,
                    "medium": 0.2,
                    "long": 0.1,
                }
            elif primary_horizon == "medium":
                weights = {
                    "immediate": 0.1,
                    "short": 0.2,
                    "medium": 0.5,
                    "long": 0.2,
                }
            else:
                weights = {
                    "immediate": 0.0,
                    "short": 0.1,
                    "medium": 0.3,
                    "long": 0.6,
                }

        predictions = {}
        for horizon in self.models.keys():
            predictions[horizon] = self.predict_single(
                target_datetime, horizon=horizon
            )

        combined = sum(
            predictions.get(h, 0) * w
            for h, w in weights.items()
            if h in predictions
        )

        features = self._get_features_for_prediction(
            target_datetime, "immediate"
        )
        if not features["is_open"]:
            return 0

        return max(0, int(round(combined)))

    def save_model(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(
                {
                    "models": self.models,
                    "scalers": self.scalers,
                    "feature_sets": self.feature_sets,
                    "historical_patterns": self.historical_patterns,
                    "training_data_summary": {
                        "min_date": self.training_data["interval_start"].min(),
                        "max_date": self.training_data["interval_start"].max(),
                        "total_intervals": len(self.training_data),
                    },
                },
                f,
            )
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.models = data["models"]
        self.scalers = data["scalers"]
        self.feature_sets = data["feature_sets"]
        self.historical_patterns = data["historical_patterns"]
        print(f"Model loaded from {filepath}")


def compare_approaches(data_path, test_dates):
    from demand_forecasting_model import CallDemandForecaster

    print("=" * 80)
    print("COMPARING SINGLE MODEL vs MULTI-HORIZON APPROACH")
    print("=" * 80)

    print("\n--- Training Single Model (Current Approach) ---")
    single_model = CallDemandForecaster()
    single_model.train(data_path)

    print("\n--- Training Multi-Horizon Model (New Approach) ---")
    multi_model = MultiHorizonForecaster()
    multi_model.train(data_path)

    print("\n" + "=" * 80)
    print("PREDICTION COMPARISON")
    print("=" * 80)

    results = []

    for test_date in test_dates:
        test_dt = pd.to_datetime(test_date)

        single_pred = single_model.predict_single_interval(test_dt)
        multi_pred = multi_model.predict_single(test_dt)
        combined_pred = multi_model.predict_combined(test_dt)
        horizon = multi_model._select_horizon(test_dt)

        results.append(
            {
                "Date": test_date,
                "Horizon": horizon,
                "Single Model": single_pred,
                "Multi-Horizon": multi_pred,
                "Combined": combined_pred,
            }
        )

    results_df = pd.DataFrame(results)
    print("\nPrediction Results:")
    print(results_df.to_string(index=False))

    return single_model, multi_model, results_df


if __name__ == "__main__":
    data_path = "mock_intuit_2year_data.csv"

    test_dates = [
        "2026-02-02 10:00:00",
        "2026-02-08 10:00:00",
        "2026-03-15 10:00:00",
        "2026-04-15 10:00:00",
        "2027-01-15 10:00:00",
    ]

    single_model, multi_model, results = compare_approaches(
        data_path, test_dates
    )

    print("\n" + "=" * 80)
    print("DETAILED DAY PREDICTION COMPARISON")
    print("=" * 80)

    future_date = "2026-04-15"
    print(f"\nPredictions for {future_date} (Tax Deadline):")

    single_day = single_model.predict_day(future_date)
    multi_day = multi_model.predict_day(future_date)

    comparison = pd.DataFrame(
        {
            "Time": single_day["interval_start"].dt.strftime("%H:%M"),
            "Single Model": single_day["predicted_calls"],
            "Multi-Horizon": multi_day["predicted_calls"],
            "Horizon Used": multi_day["horizon_used"],
        }
    )

    print("\nBusiness Hours Only:")
    business_hours = comparison[
        (comparison["Time"] >= "05:00") & (comparison["Time"] < "17:00")
    ]
    print(business_hours.to_string(index=False))

    print(
        f"\nTotal Calls (Single Model): {single_day['predicted_calls'].sum()}"
    )
    print(f"Total Calls (Multi-Horizon): {multi_day['predicted_calls'].sum()}")
