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
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


class ProductSpecificForecaster:
    def __init__(self):
        self.turbotax_model = None
        self.quickbooks_model = None
        self.turbotax_scaler = StandardScaler()
        self.quickbooks_scaler = StandardScaler()
        self.feature_columns = None
        self.max_training_date = None
        self.historical_patterns = {}

    def _load_and_prepare_data(self, data_path):
        raw_data = pd.read_csv(data_path)
        raw_data["Call start"] = pd.to_datetime(raw_data["Start time"])
        raw_data["interval_start"] = raw_data["Call start"].dt.floor("30min")

        tt_counts = (
            raw_data[raw_data["Product group"] == "TurboTax"]
            .groupby("interval_start")
            .size()
            .reset_index(name="turbotax_calls")
        )
        qb_counts = (
            raw_data[raw_data["Product group"] == "QuickBooks"]
            .groupby("interval_start")
            .size()
            .reset_index(name="quickbooks_calls")
        )

        full_range = pd.date_range(
            start=raw_data["interval_start"].min(),
            end=raw_data["interval_start"].max(),
            freq="30min",
        )
        full_df = pd.DataFrame({"interval_start": full_range})

        full_df = full_df.merge(tt_counts, on="interval_start", how="left")
        full_df = full_df.merge(qb_counts, on="interval_start", how="left")
        full_df["turbotax_calls"] = (
            full_df["turbotax_calls"].fillna(0).astype(int)
        )
        full_df["quickbooks_calls"] = (
            full_df["quickbooks_calls"].fillna(0).astype(int)
        )
        full_df["total_calls"] = (
            full_df["turbotax_calls"] + full_df["quickbooks_calls"]
        )

        return full_df.sort_values("interval_start").reset_index(drop=True)

    def _create_features(self, df, product="turbotax"):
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

        if product == "turbotax":
            df["is_peak_season"] = (
                (df["month"] >= 1) & (df["month"] <= 4)
            ).astype(int)
            df["is_tax_deadline"] = (
                (df["month"] == 4) & (df["day_of_month"] == 15)
            ).astype(int)
            df["is_tax_deadline_week"] = (
                (df["month"] == 4)
                & (df["day_of_month"] >= 10)
                & (df["day_of_month"] <= 17)
            ).astype(int)
            df["is_extension_deadline"] = (
                (df["month"] == 10) & (df["day_of_month"] == 15)
            ).astype(int)

            tax_deadline = df["interval_start"].apply(
                lambda x: datetime(x.year, 4, 15)
            )
            df["days_to_tax_deadline"] = (
                tax_deadline - df["interval_start"]
            ).dt.days
            df["days_to_tax_deadline"] = df["days_to_tax_deadline"].clip(
                -30, 120
            )

            df["tax_urgency"] = df["days_to_tax_deadline"].apply(
                lambda x: 5
                if x <= 3
                else (
                    4 if x <= 7 else (3 if x <= 14 else (2 if x <= 30 else 1))
                )
            )

            call_col = "turbotax_calls"
        else:
            df["is_peak_season"] = (
                (df["month"] == 1)
                | ((df["month"] == 3) & (df["day_of_month"] <= 15))
                | ((df["month"] == 6) & (df["day_of_month"] <= 15))
                | ((df["month"] == 9) & (df["day_of_month"] <= 15))
                | ((df["month"] == 12) & (df["day_of_month"] >= 20))
            ).astype(int)

            df["is_quarterly_deadline"] = (
                ((df["month"] == 1) & (df["day_of_month"] == 15))
                | ((df["month"] == 3) & (df["day_of_month"] == 15))
                | ((df["month"] == 6) & (df["day_of_month"] == 15))
                | ((df["month"] == 9) & (df["day_of_month"] == 15))
            ).astype(int)

            df["is_year_end"] = (
                (df["month"] == 12) & (df["day_of_month"] >= 28)
            ).astype(int)
            df["is_month_end"] = (df["day_of_month"] >= 28).astype(int)

            call_col = "quickbooks_calls"

        for lag in [1, 2, 3, 4, 48, 336]:
            df[f"lag_{lag}"] = df[call_col].shift(lag)

        df["lag_same_time_yesterday"] = df[call_col].shift(48)
        df["lag_same_time_last_week"] = df[call_col].shift(336)

        for window in [4, 8, 48, 336]:
            df[f"rolling_mean_{window}"] = (
                df[call_col]
                .shift(1)
                .rolling(window=window, min_periods=1)
                .mean()
            )
            df[f"rolling_std_{window}"] = (
                df[call_col]
                .shift(1)
                .rolling(window=window, min_periods=1)
                .std()
            )

        df["ewm_mean_12"] = (
            df[call_col].shift(1).ewm(span=12, adjust=False).mean()
        )
        df["hourly_trend"] = df[call_col].shift(1).diff(1)

        return df

    def _get_feature_columns(self, product="turbotax"):
        base_features = [
            "hour",
            "day_of_week",
            "month",
            "day_of_month",
            "is_open",
            "is_business_hours",
            "is_peak_season",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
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
            "rolling_mean_48",
            "rolling_mean_336",
            "ewm_mean_12",
            "hourly_trend",
        ]

        if product == "turbotax":
            return base_features + [
                "is_tax_deadline",
                "is_tax_deadline_week",
                "is_extension_deadline",
                "days_to_tax_deadline",
                "tax_urgency",
            ]
        else:
            return base_features + [
                "is_quarterly_deadline",
                "is_year_end",
                "is_month_end",
            ]

    def _compute_historical_patterns(self, df):
        df = df.copy()
        df["hour"] = df["interval_start"].dt.hour
        df["minute"] = df["interval_start"].dt.minute
        df["day_of_week"] = df["interval_start"].dt.dayofweek
        df["month"] = df["interval_start"].dt.month

        self.historical_patterns = {
            "turbotax": {
                "by_dow_hour": df.groupby(["day_of_week", "hour", "minute"])[
                    "turbotax_calls"
                ]
                .agg(["mean", "std"])
                .to_dict(),
                "by_month_dow_hour": df.groupby(
                    ["month", "day_of_week", "hour"]
                )["turbotax_calls"]
                .agg(["mean", "std"])
                .to_dict(),
                "overall_mean": df["turbotax_calls"].mean(),
                "overall_std": df["turbotax_calls"].std(),
            },
            "quickbooks": {
                "by_dow_hour": df.groupby(["day_of_week", "hour", "minute"])[
                    "quickbooks_calls"
                ]
                .agg(["mean", "std"])
                .to_dict(),
                "by_month_dow_hour": df.groupby(
                    ["month", "day_of_week", "hour"]
                )["quickbooks_calls"]
                .agg(["mean", "std"])
                .to_dict(),
                "overall_mean": df["quickbooks_calls"].mean(),
                "overall_std": df["quickbooks_calls"].std(),
            },
        }

    def train(self, data_path):
        print("=" * 70)
        print("TRAINING PRODUCT-SPECIFIC FORECASTERS")
        print("=" * 70)

        print("\nLoading and preparing data...")
        df = self._load_and_prepare_data(data_path)
        self.max_training_date = df["interval_start"].max()

        self._compute_historical_patterns(df)

        print("\n" + "-" * 70)
        print("Training TURBOTAX model")
        print("-" * 70)

        df_tt = self._create_features(df.copy(), product="turbotax")
        tt_features = self._get_feature_columns("turbotax")
        tt_features = [f for f in tt_features if f in df_tt.columns]

        df_tt_clean = df_tt.dropna(subset=tt_features + ["turbotax_calls"])
        X_tt = df_tt_clean[tt_features]
        y_tt = df_tt_clean["turbotax_calls"]

        split_idx = int(len(X_tt) * 0.8)
        X_train, X_test = X_tt.iloc[:split_idx], X_tt.iloc[split_idx:]
        y_train, y_test = y_tt.iloc[:split_idx], y_tt.iloc[split_idx:]

        X_train_scaled = self.turbotax_scaler.fit_transform(X_train)
        X_test_scaled = self.turbotax_scaler.transform(X_test)

        self.turbotax_model = VotingRegressor(
            [
                (
                    "gb",
                    GradientBoostingRegressor(
                        n_estimators=100, max_depth=5, random_state=42
                    ),
                ),
                (
                    "rf",
                    RandomForestRegressor(
                        n_estimators=100,
                        max_depth=10,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
        self.turbotax_model.fit(X_train_scaled, y_train)

        y_pred = np.maximum(self.turbotax_model.predict(X_test_scaled), 0)
        tt_mae = mean_absolute_error(y_test, y_pred)
        tt_r2 = r2_score(y_test, y_pred)

        print(f"  Features: {len(tt_features)}")
        print(f"  Test MAE: {tt_mae:.4f}")
        print(f"  Test R²: {tt_r2:.4f}")

        print("\n" + "-" * 70)
        print("Training QUICKBOOKS model")
        print("-" * 70)

        df_qb = self._create_features(df.copy(), product="quickbooks")
        qb_features = self._get_feature_columns("quickbooks")
        qb_features = [f for f in qb_features if f in df_qb.columns]

        df_qb_clean = df_qb.dropna(subset=qb_features + ["quickbooks_calls"])
        X_qb = df_qb_clean[qb_features]
        y_qb = df_qb_clean["quickbooks_calls"]

        split_idx = int(len(X_qb) * 0.8)
        X_train, X_test = X_qb.iloc[:split_idx], X_qb.iloc[split_idx:]
        y_train, y_test = y_qb.iloc[:split_idx], y_qb.iloc[split_idx:]

        X_train_scaled = self.quickbooks_scaler.fit_transform(X_train)
        X_test_scaled = self.quickbooks_scaler.transform(X_test)

        self.quickbooks_model = VotingRegressor(
            [
                (
                    "gb",
                    GradientBoostingRegressor(
                        n_estimators=100, max_depth=5, random_state=42
                    ),
                ),
                (
                    "rf",
                    RandomForestRegressor(
                        n_estimators=100,
                        max_depth=10,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
        self.quickbooks_model.fit(X_train_scaled, y_train)

        y_pred = np.maximum(self.quickbooks_model.predict(X_test_scaled), 0)
        qb_mae = mean_absolute_error(y_test, y_pred)
        qb_r2 = r2_score(y_test, y_pred)

        print(f"  Features: {len(qb_features)}")
        print(f"  Test MAE: {qb_mae:.4f}")
        print(f"  Test R²: {qb_r2:.4f}")

        self.turbotax_features = tt_features
        self.quickbooks_features = qb_features

        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)

    def predict(self, target_datetime, product="both"):
        if isinstance(target_datetime, str):
            target_datetime = pd.to_datetime(target_datetime)

        dow = target_datetime.weekday()
        hour = target_datetime.hour

        is_open = (dow < 5) and (5 <= hour < 17)
        if not is_open:
            if product == "both":
                return {"turbotax": 0, "quickbooks": 0, "total": 0}
            return 0

        results = {}

        if product in ["turbotax", "both"]:
            features = self._build_prediction_features(
                target_datetime, "turbotax"
            )
            X = pd.DataFrame([features])[self.turbotax_features]
            X = X.fillna(0)
            X_scaled = self.turbotax_scaler.transform(X)
            tt_pred = max(
                0, int(round(self.turbotax_model.predict(X_scaled)[0]))
            )
            results["turbotax"] = tt_pred

        if product in ["quickbooks", "both"]:
            features = self._build_prediction_features(
                target_datetime, "quickbooks"
            )
            X = pd.DataFrame([features])[self.quickbooks_features]
            X = X.fillna(0)
            X_scaled = self.quickbooks_scaler.transform(X)
            qb_pred = max(
                0, int(round(self.quickbooks_model.predict(X_scaled)[0]))
            )
            results["quickbooks"] = qb_pred

        if product == "both":
            results["total"] = results["turbotax"] + results["quickbooks"]
            return results

        return results.get(product, 0)

    def _build_prediction_features(self, target_dt, product):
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

        patterns = self.historical_patterns[product]
        key = (features["day_of_week"], features["hour"], features["minute"])

        if key in patterns["by_dow_hour"]["mean"]:
            hist_mean = patterns["by_dow_hour"]["mean"][key]
            hist_std = patterns["by_dow_hour"]["std"].get(key, 1)
        else:
            hist_mean = patterns["overall_mean"]
            hist_std = patterns["overall_std"]

        if product == "turbotax":
            features["is_peak_season"] = int(1 <= features["month"] <= 4)
            features["is_tax_deadline"] = int(
                features["month"] == 4 and features["day_of_month"] == 15
            )
            features["is_tax_deadline_week"] = int(
                features["month"] == 4 and 10 <= features["day_of_month"] <= 17
            )
            features["is_extension_deadline"] = int(
                features["month"] == 10 and features["day_of_month"] == 15
            )

            tax_deadline = datetime(target_dt.year, 4, 15)
            features["days_to_tax_deadline"] = max(
                -30, min(120, (tax_deadline - target_dt).days)
            )
            features["tax_urgency"] = (
                5
                if features["days_to_tax_deadline"] <= 3
                else (
                    4
                    if features["days_to_tax_deadline"] <= 7
                    else (
                        3
                        if features["days_to_tax_deadline"] <= 14
                        else (
                            2 if features["days_to_tax_deadline"] <= 30 else 1
                        )
                    )
                )
            )
        else:
            features["is_peak_season"] = int(
                features["month"] == 1
                or (features["month"] == 3 and features["day_of_month"] <= 15)
                or (features["month"] == 6 and features["day_of_month"] <= 15)
                or (features["month"] == 9 and features["day_of_month"] <= 15)
                or (features["month"] == 12 and features["day_of_month"] >= 20)
            )
            features["is_quarterly_deadline"] = int(
                (features["month"] == 1 and features["day_of_month"] == 15)
                or (features["month"] == 3 and features["day_of_month"] == 15)
                or (features["month"] == 6 and features["day_of_month"] == 15)
                or (features["month"] == 9 and features["day_of_month"] == 15)
            )
            features["is_year_end"] = int(
                features["month"] == 12 and features["day_of_month"] >= 28
            )
            features["is_month_end"] = int(features["day_of_month"] >= 28)

        for lag in [1, 2, 3, 4, 48, 336]:
            features[f"lag_{lag}"] = hist_mean
        features["lag_same_time_yesterday"] = hist_mean
        features["lag_same_time_last_week"] = hist_mean

        for window in [4, 8, 48, 336]:
            features[f"rolling_mean_{window}"] = hist_mean
            features[f"rolling_std_{window}"] = hist_std

        features["ewm_mean_12"] = hist_mean
        features["hourly_trend"] = 0

        return features

    def predict_day(self, target_date):
        if isinstance(target_date, str):
            target_date = pd.to_datetime(target_date).date()

        results = []
        current = datetime.combine(target_date, datetime.min.time())

        for _ in range(48):
            pred = self.predict(current, product="both")
            results.append(
                {
                    "interval_start": current,
                    "turbotax_calls": pred["turbotax"],
                    "quickbooks_calls": pred["quickbooks"],
                    "total_calls": pred["total"],
                }
            )
            current += timedelta(minutes=30)

        return pd.DataFrame(results)

    def save_model(self, filepath):
        with open(filepath, "wb") as f:
            pickle.dump(
                {
                    "turbotax_model": self.turbotax_model,
                    "quickbooks_model": self.quickbooks_model,
                    "turbotax_scaler": self.turbotax_scaler,
                    "quickbooks_scaler": self.quickbooks_scaler,
                    "turbotax_features": self.turbotax_features,
                    "quickbooks_features": self.quickbooks_features,
                    "historical_patterns": self.historical_patterns,
                    "max_training_date": self.max_training_date,
                },
                f,
            )
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        self.turbotax_model = data["turbotax_model"]
        self.quickbooks_model = data["quickbooks_model"]
        self.turbotax_scaler = data["turbotax_scaler"]
        self.quickbooks_scaler = data["quickbooks_scaler"]
        self.turbotax_features = data["turbotax_features"]
        self.quickbooks_features = data["quickbooks_features"]
        self.historical_patterns = data["historical_patterns"]
        self.max_training_date = data["max_training_date"]
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    forecaster = ProductSpecificForecaster()
    forecaster.train("mock_intuit_2year_data.csv")

    print("\n" + "=" * 70)
    print("TESTING PREDICTIONS")
    print("=" * 70)

    test_dates = [
        ("2026-02-02 10:00", "Regular day"),
        ("2026-04-15 10:00", "Tax deadline (TurboTax peak)"),
        ("2026-01-15 10:00", "Q4 estimated tax due (QuickBooks peak)"),
        ("2026-06-15 10:00", "Q2 estimated tax due"),
    ]

    for date_str, desc in test_dates:
        pred = forecaster.predict(date_str)
        print(f"{desc}:")
        print(
            f"  TurboTax: {pred['turbotax']} | QuickBooks: {pred['quickbooks']} | Total: {pred['total']}"
        )

    forecaster.save_model("product_forecast_model.pkl")
