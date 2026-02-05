from datetime import timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


class DataValidator:
    REQUIRED_COLUMNS = [
        "Date",
        "Arrival time",
        "Start time",
        "End time",
        "Customer ID",
        "Expert ID",
        "Answered?",
        "Product group",
        "DURATION OF CALL",
    ]

    OPTIONAL_COLUMNS = [
        "Communication channel",
        "Skill certifications",
        "Avg handle time by expert",
        "Resolution Rate By expert",
        "Transfer Rate by expert",
        "Satisfaction score given from customers",
        "Customer History / Contact history",
        "Self service attempts before calling",
        "Session ID / Contact ID",
        "Expert assigned",
        "Resolution outcome",
        "Transfer destination",
        "Number of transfers in session",
        "Post resolution behavior",
        "Transfer Flag",
        "First Call Resolution",
        "Hold time during call",
        "OCCUPANCY",
    ]

    def __init__(self):
        self.validation_report = {}
        self.warnings = []
        self.errors = []

    def validate(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        self.warnings = []
        self.errors = []
        self.validation_report = {
            "original_rows": len(df),
            "original_columns": list(df.columns),
            "issues_found": [],
            "rows_removed": 0,
            "rows_modified": 0,
        }

        df = self._check_required_columns(df)
        df = self._validate_dates(df)
        df = self._validate_numeric_fields(df)
        df = self._validate_categorical_fields(df)
        df = self._detect_duplicates(df)
        df = self._detect_outliers(df)
        df = self._check_business_hours(df)
        df = self._validate_temporal_consistency(df)

        self.validation_report["final_rows"] = len(df)
        self.validation_report["warnings"] = self.warnings
        self.validation_report["errors"] = self.errors
        self.validation_report["data_quality_score"] = (
            self._calculate_quality_score(df)
        )

        return df, self.validation_report

    def _check_required_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [
            col for col in self.REQUIRED_COLUMNS if col not in df.columns
        ]

        if missing:
            self.errors.append(f"Missing required columns: {missing}")
            raise ValueError(f"Missing required columns: {missing}")

        for col in self.OPTIONAL_COLUMNS:
            if col not in df.columns:
                self.warnings.append(
                    f"Optional column '{col}' not found - some features may be unavailable"
                )

        return df

    def _validate_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        date_columns = ["Date", "Arrival time", "Start time", "End time"]

        for col in date_columns:
            if col not in df.columns:
                continue

            try:
                if col == "Date":
                    df[col] = pd.to_datetime(
                        df[col], format="%m/%d/%Y", errors="coerce"
                    )
                else:
                    df[col] = pd.to_datetime(df[col], errors="coerce")
            except Exception as e:
                self.warnings.append(f"Error parsing {col}: {e}")

        null_dates = df["Arrival time"].isna().sum()
        if null_dates > 0:
            self.warnings.append(
                f"Found {null_dates} rows with invalid Arrival time - removing"
            )
            df = df.dropna(subset=["Arrival time"])
            self.validation_report["rows_removed"] += null_dates

        if "Start time" in df.columns and "End time" in df.columns:
            invalid_sequence = (df["End time"] < df["Start time"]).sum()
            if invalid_sequence > 0:
                self.warnings.append(
                    f"Found {invalid_sequence} rows where End time < Start time"
                )

        return df

    def _validate_numeric_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_fields = {
            "DURATION OF CALL": (0, 7200),
            "Hold time during call": (0, 3600),
            "OCCUPANCY": (0, 1),
            "Customer History / Contact history": (0, 100),
            "Number of transfers in session": (0, 10),
            "Avg handle time by expert": (60, 3600),
            "Resolution Rate By expert": (0, 1),
            "Transfer Rate by expert": (0, 1),
            "Satisfaction score given from customers": (1, 5),
        }

        for field, (min_val, max_val) in numeric_fields.items():
            if field not in df.columns:
                continue

            df[field] = pd.to_numeric(df[field], errors="coerce")

            null_count = df[field].isna().sum()
            if null_count > 0:
                median_val = df[field].median()
                df[field] = df[field].fillna(median_val)
                self.warnings.append(
                    f"Filled {null_count} null values in '{field}' with median ({median_val:.2f})"
                )
                self.validation_report["rows_modified"] += null_count

            below_min = (df[field] < min_val).sum()
            above_max = (df[field] > max_val).sum()

            if below_min > 0:
                df.loc[df[field] < min_val, field] = min_val
                self.warnings.append(
                    f"Capped {below_min} values in '{field}' to minimum ({min_val})"
                )

            if above_max > 0:
                df.loc[df[field] > max_val, field] = max_val
                self.warnings.append(
                    f"Capped {above_max} values in '{field}' to maximum ({max_val})"
                )

        return df

    def _validate_categorical_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        categorical_validations = {
            "Answered?": ["Yes", "No"],
            "Product group": ["TurboTax", "QuickBooks"],
            "Transfer Flag": ["Yes", "No"],
            "First Call Resolution": ["Yes", "No"],
            "Resolution outcome": ["Resolved", "Transferred", "Abandoned"],
        }

        for field, valid_values in categorical_validations.items():
            if field not in df.columns:
                continue

            df[field] = df[field].astype(str).str.strip()

            invalid = ~df[field].isin(valid_values + ["nan", "None", ""])
            invalid_count = invalid.sum()

            if invalid_count > 0:
                invalid_vals = df.loc[invalid, field].unique()[:5]
                self.warnings.append(
                    f"Found {invalid_count} invalid values in '{field}': {invalid_vals}"
                )

                most_common = df.loc[~invalid, field].mode()
                if len(most_common) > 0:
                    df.loc[invalid, field] = most_common[0]

        return df

    def _detect_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Session ID / Contact ID" in df.columns:
            duplicates = df.duplicated(
                subset=["Session ID / Contact ID"], keep="first"
            )
            dup_count = duplicates.sum()

            if dup_count > 0:
                self.warnings.append(
                    f"Found {dup_count} duplicate Session IDs - keeping first occurrence"
                )
                df = df[~duplicates]
                self.validation_report["rows_removed"] += dup_count

        time_duplicates = df.duplicated(
            subset=["Arrival time", "Customer ID"], keep="first"
        )
        time_dup_count = time_duplicates.sum()

        if time_dup_count > 0:
            self.warnings.append(
                f"Found {time_dup_count} potential duplicate calls (same customer, same time)"
            )

        return df

    def _detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Arrival time" not in df.columns:
            return df

        df["_date"] = df["Arrival time"].dt.date
        daily_counts = df.groupby("_date").size()

        Q1 = daily_counts.quantile(0.25)
        Q3 = daily_counts.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 3 * IQR
        upper_bound = Q3 + 3 * IQR

        outlier_dates_low = daily_counts[
            daily_counts < lower_bound
        ].index.tolist()
        outlier_dates_high = daily_counts[
            daily_counts > upper_bound
        ].index.tolist()

        if outlier_dates_low:
            self.warnings.append(
                f"Unusually LOW call volume on {len(outlier_dates_low)} days: {outlier_dates_low[:3]}..."
            )

        if outlier_dates_high:
            self.warnings.append(
                f"Unusually HIGH call volume on {len(outlier_dates_high)} days: {outlier_dates_high[:3]}..."
            )

        self.validation_report["outlier_dates"] = {
            "low_volume": outlier_dates_low,
            "high_volume": outlier_dates_high,
            "daily_stats": {
                "mean": daily_counts.mean(),
                "std": daily_counts.std(),
                "min": daily_counts.min(),
                "max": daily_counts.max(),
            },
        }

        df = df.drop("_date", axis=1)

        return df

    def _check_business_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Arrival time" not in df.columns:
            return df

        df["_hour"] = df["Arrival time"].dt.hour
        df["_dow"] = df["Arrival time"].dt.dayofweek

        outside_hours = (
            (df["_hour"] < 5) | (df["_hour"] >= 17) | (df["_dow"] >= 5)
        ).sum()

        if outside_hours > 0:
            pct = (outside_hours / len(df)) * 100
            self.warnings.append(
                f"Found {outside_hours} calls ({pct:.1f}%) outside business hours (Mon-Fri 5am-5pm)"
            )

            if pct > 5:
                self.errors.append(
                    f"WARNING: {pct:.1f}% of calls are outside business hours - verify business hours assumption"
                )

        df = df.drop(["_hour", "_dow"], axis=1)

        return df

    def _validate_temporal_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Arrival time" not in df.columns:
            return df

        df = df.sort_values("Arrival time")

        date_range = df["Arrival time"].max() - df["Arrival time"].min()
        expected_days = date_range.days

        df["_date"] = df["Arrival time"].dt.date
        actual_days = df["_date"].nunique()

        missing_days = expected_days - actual_days
        if missing_days > 0:
            pct_missing = (missing_days / expected_days) * 100
            self.warnings.append(
                f"Data spans {expected_days} days but only {actual_days} have records ({pct_missing:.1f}% missing)"
            )

            if pct_missing > 10:
                self.errors.append(
                    f"WARNING: {pct_missing:.1f}% of days have no data - check for data gaps"
                )

        df = df.drop("_date", axis=1)

        time_gaps = df["Arrival time"].diff()
        large_gaps = time_gaps[time_gaps > timedelta(hours=24)]

        if len(large_gaps) > 0:
            self.warnings.append(
                f"Found {len(large_gaps)} gaps > 24 hours in the data"
            )

        return df

    def _calculate_quality_score(self, df: pd.DataFrame) -> float:
        score = 100.0

        score -= len(self.errors) * 10
        score -= len(self.warnings) * 2

        if self.validation_report["original_rows"] > 0:
            removal_pct = (
                self.validation_report["rows_removed"]
                / self.validation_report["original_rows"]
            ) * 100
            score -= removal_pct

        return max(0, min(100, score))

    def print_report(self):
        print("\n" + "=" * 70)
        print("DATA VALIDATION REPORT")
        print("=" * 70)

        print(f"\nOriginal rows: {self.validation_report['original_rows']:,}")
        print(f"Final rows: {self.validation_report['final_rows']:,}")
        print(f"Rows removed: {self.validation_report['rows_removed']:,}")
        print(f"Rows modified: {self.validation_report['rows_modified']:,}")
        print(
            f"Data quality score: {self.validation_report['data_quality_score']:.1f}/100"
        )

        if self.errors:
            print(f"\n❌ ERRORS ({len(self.errors)}):")
            for err in self.errors:
                print(f"  • {err}")

        if self.warnings:
            print(f"\n⚠️ WARNINGS ({len(self.warnings)}):")
            for warn in self.warnings:
                print(f"  • {warn}")

        if not self.errors and not self.warnings:
            print("\n✅ No issues found!")

        print("\n" + "=" * 70)


class AnomalyDetector:
    def __init__(self, sensitivity: float = 2.0):
        self.sensitivity = sensitivity
        self.baseline_stats = {}

    def fit(self, df: pd.DataFrame):
        if (
            "interval_start" not in df.columns
            or "call_count" not in df.columns
        ):
            raise ValueError(
                "DataFrame must have 'interval_start' and 'call_count' columns"
            )

        df = df.copy()
        df["hour"] = df["interval_start"].dt.hour
        df["dow"] = df["interval_start"].dt.dayofweek
        df["month"] = df["interval_start"].dt.month

        self.baseline_stats = {
            "overall": {
                "mean": df["call_count"].mean(),
                "std": df["call_count"].std(),
            },
            "by_hour": df.groupby("hour")["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "by_dow": df.groupby("dow")["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
            "by_dow_hour": df.groupby(["dow", "hour"])["call_count"]
            .agg(["mean", "std"])
            .to_dict(),
        }

        return self

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.baseline_stats:
            raise ValueError("Must call fit() before detect()")

        df = df.copy()
        df["hour"] = df["interval_start"].dt.hour
        df["dow"] = df["interval_start"].dt.dayofweek

        df["expected_calls"] = df.apply(
            lambda row: self._get_expected(row["dow"], row["hour"]), axis=1
        )
        df["expected_std"] = df.apply(
            lambda row: self._get_expected_std(row["dow"], row["hour"]), axis=1
        )

        df["z_score"] = (df["call_count"] - df["expected_calls"]) / df[
            "expected_std"
        ].replace(0, 1)

        df["is_anomaly"] = df["z_score"].abs() > self.sensitivity
        df["anomaly_type"] = "normal"
        df.loc[df["z_score"] > self.sensitivity, "anomaly_type"] = "spike"
        df.loc[df["z_score"] < -self.sensitivity, "anomaly_type"] = "drop"

        df["deviation_pct"] = (
            (df["call_count"] - df["expected_calls"])
            / df["expected_calls"].replace(0, 1)
            * 100
        )

        return df

    def _get_expected(self, dow, hour):
        key = (dow, hour)
        if key in self.baseline_stats["by_dow_hour"]["mean"]:
            return self.baseline_stats["by_dow_hour"]["mean"][key]
        return self.baseline_stats["overall"]["mean"]

    def _get_expected_std(self, dow, hour):
        key = (dow, hour)
        if key in self.baseline_stats["by_dow_hour"]["std"]:
            std = self.baseline_stats["by_dow_hour"]["std"][key]
            return std if std > 0 else self.baseline_stats["overall"]["std"]
        return self.baseline_stats["overall"]["std"]

    def get_anomaly_summary(self, df: pd.DataFrame) -> Dict:
        anomalies = df[df["is_anomaly"]]

        return {
            "total_anomalies": len(anomalies),
            "spikes": len(anomalies[anomalies["anomaly_type"] == "spike"]),
            "drops": len(anomalies[anomalies["anomaly_type"] == "drop"]),
            "anomaly_rate": len(anomalies) / len(df) * 100
            if len(df) > 0
            else 0,
            "top_spikes": anomalies[anomalies["anomaly_type"] == "spike"]
            .nlargest(5, "z_score")[
                ["interval_start", "call_count", "expected_calls", "z_score"]
            ]
            .to_dict("records"),
            "top_drops": anomalies[anomalies["anomaly_type"] == "drop"]
            .nsmallest(5, "z_score")[
                ["interval_start", "call_count", "expected_calls", "z_score"]
            ]
            .to_dict("records"),
        }


class PredictionConfidence:
    def __init__(self, n_bootstrap: int = 100):
        self.n_bootstrap = n_bootstrap
        self.historical_errors = []

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray):
        self.historical_errors = y_true - y_pred
        self.error_std = np.std(self.historical_errors)
        self.error_mean = np.mean(self.historical_errors)

        self.error_percentiles = {
            5: np.percentile(self.historical_errors, 5),
            25: np.percentile(self.historical_errors, 25),
            50: np.percentile(self.historical_errors, 50),
            75: np.percentile(self.historical_errors, 75),
            95: np.percentile(self.historical_errors, 95),
        }

        return self

    def get_prediction_interval(
        self, point_prediction: float, confidence: float = 0.90
    ) -> Tuple[float, float]:
        alpha = 1 - confidence
        lower_pct = alpha / 2 * 100
        upper_pct = (1 - alpha / 2) * 100

        lower_error = np.percentile(self.historical_errors, lower_pct)
        upper_error = np.percentile(self.historical_errors, upper_pct)

        lower_bound = max(0, point_prediction + lower_error)
        upper_bound = point_prediction + upper_error

        return (lower_bound, upper_bound)

    def get_prediction_with_confidence(
        self,
        point_prediction: float,
        confidences: List[float] = [0.50, 0.80, 0.95],
    ) -> Dict:
        result = {"point_prediction": point_prediction, "intervals": {}}

        for conf in confidences:
            lower, upper = self.get_prediction_interval(point_prediction, conf)
            result["intervals"][f"{int(conf*100)}%"] = {
                "lower": round(lower, 1),
                "upper": round(upper, 1),
            }

        return result


if __name__ == "__main__":
    validator = DataValidator()

    print("Loading data...")
    df = pd.read_csv("mock_intuit_2year_data.csv")

    print("Validating data...")
    df_clean, report = validator.validate(df)
    validator.print_report()
