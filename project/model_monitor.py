import json
import os
from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class ModelMonitor:
    def __init__(
        self,
        model_name: str = "demand_forecaster",
        log_dir: str = "model_logs",
    ):
        self.model_name = model_name
        self.log_dir = log_dir
        self.predictions_log = []
        self.performance_history = []
        self.drift_alerts = []

        self.baseline_metrics = None
        self.baseline_feature_stats = None

        os.makedirs(log_dir, exist_ok=True)

    def set_baseline(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        feature_df: pd.DataFrame = None,
    ):
        self.baseline_metrics = {
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "r2": r2_score(y_true, y_pred),
            "mean_actual": np.mean(y_true),
            "std_actual": np.std(y_true),
            "mean_pred": np.mean(y_pred),
            "std_pred": np.std(y_pred),
            "timestamp": datetime.now().isoformat(),
        }

        if feature_df is not None:
            self.baseline_feature_stats = {}
            for col in feature_df.select_dtypes(include=[np.number]).columns:
                self.baseline_feature_stats[col] = {
                    "mean": feature_df[col].mean(),
                    "std": feature_df[col].std(),
                    "min": feature_df[col].min(),
                    "max": feature_df[col].max(),
                }

        self._save_baseline()
        print(
            f"Baseline set: MAE={self.baseline_metrics['mae']:.4f}, R²={self.baseline_metrics['r2']:.4f}"
        )

    def log_prediction(
        self,
        timestamp: datetime,
        predicted: float,
        actual: float = None,
        features: Dict = None,
    ):
        entry = {
            "timestamp": timestamp.isoformat()
            if isinstance(timestamp, datetime)
            else timestamp,
            "predicted": predicted,
            "actual": actual,
            "logged_at": datetime.now().isoformat(),
        }

        if actual is not None:
            entry["error"] = actual - predicted
            entry["abs_error"] = abs(actual - predicted)
            entry["pct_error"] = abs(actual - predicted) / max(actual, 1) * 100

        if features:
            entry["features"] = features

        self.predictions_log.append(entry)

        if len(self.predictions_log) >= 100:
            self._flush_predictions_log()

    def update_actuals(self, timestamps: List[datetime], actuals: List[float]):
        timestamp_map = {
            ts.isoformat() if isinstance(ts, datetime) else ts: actual
            for ts, actual in zip(timestamps, actuals)
        }

        updated = 0
        for entry in self.predictions_log:
            if entry["actual"] is None and entry["timestamp"] in timestamp_map:
                entry["actual"] = timestamp_map[entry["timestamp"]]
                entry["error"] = entry["actual"] - entry["predicted"]
                entry["abs_error"] = abs(entry["error"])
                entry["pct_error"] = (
                    abs(entry["error"]) / max(entry["actual"], 1) * 100
                )
                updated += 1

        return updated

    def calculate_recent_performance(self, window_hours: int = 24) -> Dict:
        cutoff = datetime.now() - timedelta(hours=window_hours)

        recent = [
            e
            for e in self.predictions_log
            if e["actual"] is not None
            and datetime.fromisoformat(e["timestamp"]) > cutoff
        ]

        if len(recent) < 10:
            return {"status": "insufficient_data", "samples": len(recent)}

        y_true = np.array([e["actual"] for e in recent])
        y_pred = np.array([e["predicted"] for e in recent])

        metrics = {
            "window_hours": window_hours,
            "samples": len(recent),
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "r2": r2_score(y_true, y_pred),
            "mean_actual": np.mean(y_true),
            "mean_predicted": np.mean(y_pred),
            "mean_error": np.mean(y_pred - y_true),
            "timestamp": datetime.now().isoformat(),
        }

        self.performance_history.append(metrics)

        return metrics

    def check_drift(
        self,
        current_metrics: Dict = None,
        threshold_mae_increase: float = 0.5,
        threshold_r2_decrease: float = 0.1,
    ) -> Dict:
        if self.baseline_metrics is None:
            return {"status": "no_baseline", "message": "Baseline not set"}

        if current_metrics is None:
            current_metrics = self.calculate_recent_performance()

        if current_metrics.get("status") == "insufficient_data":
            return {
                "status": "insufficient_data",
                "message": "Not enough recent data",
            }

        drift_result = {
            "timestamp": datetime.now().isoformat(),
            "baseline_mae": self.baseline_metrics["mae"],
            "current_mae": current_metrics["mae"],
            "baseline_r2": self.baseline_metrics["r2"],
            "current_r2": current_metrics["r2"],
            "mae_change": current_metrics["mae"]
            - self.baseline_metrics["mae"],
            "r2_change": current_metrics["r2"] - self.baseline_metrics["r2"],
            "alerts": [],
        }

        if current_metrics["mae"] > self.baseline_metrics["mae"] * (
            1 + threshold_mae_increase
        ):
            alert = f"MAE increased by {drift_result['mae_change']:.4f} ({drift_result['mae_change']/self.baseline_metrics['mae']*100:.1f}%)"
            drift_result["alerts"].append(alert)

        if (
            current_metrics["r2"]
            < self.baseline_metrics["r2"] - threshold_r2_decrease
        ):
            alert = f"R² decreased by {abs(drift_result['r2_change']):.4f}"
            drift_result["alerts"].append(alert)

        mean_shift = abs(
            current_metrics["mean_actual"]
            - self.baseline_metrics["mean_actual"]
        )
        if mean_shift > self.baseline_metrics["std_actual"] * 2:
            alert = f"Significant shift in actual call volume (mean changed by {mean_shift:.2f})"
            drift_result["alerts"].append(alert)

        if current_metrics["mean_error"] > self.baseline_metrics["mae"] * 0.5:
            alert = f"Systematic bias detected: predictions are {current_metrics['mean_error']:.2f} too high on average"
            drift_result["alerts"].append(alert)
        elif (
            current_metrics["mean_error"] < -self.baseline_metrics["mae"] * 0.5
        ):
            alert = f"Systematic bias detected: predictions are {abs(current_metrics['mean_error']):.2f} too low on average"
            drift_result["alerts"].append(alert)

        drift_result["drift_detected"] = len(drift_result["alerts"]) > 0
        drift_result["severity"] = (
            "high"
            if len(drift_result["alerts"]) >= 2
            else ("medium" if len(drift_result["alerts"]) == 1 else "none")
        )

        if drift_result["drift_detected"]:
            self.drift_alerts.append(drift_result)

        return drift_result

    def check_feature_drift(self, current_features: pd.DataFrame) -> Dict:
        if self.baseline_feature_stats is None:
            return {
                "status": "no_baseline",
                "message": "Feature baseline not set",
            }

        drift_features = []

        for col in current_features.select_dtypes(include=[np.number]).columns:
            if col not in self.baseline_feature_stats:
                continue

            baseline = self.baseline_feature_stats[col]
            current_mean = current_features[col].mean()
            current_features[col].std()

            if baseline["std"] > 0:
                z_score = (
                    abs(current_mean - baseline["mean"]) / baseline["std"]
                )
                if z_score > 3:
                    drift_features.append(
                        {
                            "feature": col,
                            "baseline_mean": baseline["mean"],
                            "current_mean": current_mean,
                            "z_score": z_score,
                        }
                    )

        return {
            "drift_detected": len(drift_features) > 0,
            "drifted_features": drift_features,
            "total_features_checked": len(self.baseline_feature_stats),
        }

    def get_recommendations(self, drift_result: Dict) -> List[str]:
        recommendations = []

        if not drift_result.get("drift_detected", False):
            recommendations.append(
                "Model performance is within acceptable bounds. No action required."
            )
            return recommendations

        for alert in drift_result.get("alerts", []):
            if "MAE increased" in alert:
                recommendations.append(
                    "Consider retraining the model with recent data."
                )
                recommendations.append(
                    "Check for unusual events or holidays affecting call patterns."
                )

            if "R² decreased" in alert:
                recommendations.append(
                    "Model explanatory power has decreased - patterns may have changed."
                )
                recommendations.append(
                    "Review feature engineering and consider adding new features."
                )

            if "shift in actual call volume" in alert:
                recommendations.append(
                    "Call volume patterns have shifted significantly."
                )
                recommendations.append(
                    "Check for business changes (marketing campaigns, product launches, etc.)"
                )

            if "Systematic bias" in alert:
                recommendations.append(
                    "Model has systematic prediction errors."
                )
                recommendations.append(
                    "Apply bias correction or retrain with recent data."
                )

        if drift_result.get("severity") == "high":
            recommendations.append(
                "⚠️ HIGH PRIORITY: Consider immediate model retraining."
            )

        return list(set(recommendations))

    def generate_report(self) -> str:
        report = []
        report.append("=" * 70)
        report.append("MODEL MONITORING REPORT")
        report.append(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        report.append("=" * 70)

        if self.baseline_metrics:
            report.append("\n--- BASELINE METRICS ---")
            report.append(f"MAE: {self.baseline_metrics['mae']:.4f}")
            report.append(f"RMSE: {self.baseline_metrics['rmse']:.4f}")
            report.append(f"R²: {self.baseline_metrics['r2']:.4f}")
            report.append(f"Set on: {self.baseline_metrics['timestamp']}")

        current = self.calculate_recent_performance()
        if current.get("status") != "insufficient_data":
            report.append("\n--- RECENT PERFORMANCE (24h) ---")
            report.append(f"Samples: {current['samples']}")
            report.append(f"MAE: {current['mae']:.4f}")
            report.append(f"RMSE: {current['rmse']:.4f}")
            report.append(f"R²: {current['r2']:.4f}")
            report.append(f"Mean Error: {current['mean_error']:.4f}")

        drift = self.check_drift(current)
        if drift.get("status") not in ["no_baseline", "insufficient_data"]:
            report.append("\n--- DRIFT ANALYSIS ---")
            report.append(
                f"Drift Detected: {'YES' if drift['drift_detected'] else 'No'}"
            )
            report.append(f"Severity: {drift['severity'].upper()}")

            if drift["alerts"]:
                report.append("\nAlerts:")
                for alert in drift["alerts"]:
                    report.append(f"  • {alert}")

            recommendations = self.get_recommendations(drift)
            if recommendations:
                report.append("\nRecommendations:")
                for rec in recommendations:
                    report.append(f"  • {rec}")

        report.append("\n" + "=" * 70)

        return "\n".join(report)

    def _save_baseline(self):
        filepath = os.path.join(
            self.log_dir, f"{self.model_name}_baseline.json"
        )
        with open(filepath, "w") as f:
            json.dump(
                {
                    "metrics": self.baseline_metrics,
                    "feature_stats": self.baseline_feature_stats,
                },
                f,
                indent=2,
                default=str,
            )

    def _load_baseline(self):
        filepath = os.path.join(
            self.log_dir, f"{self.model_name}_baseline.json"
        )
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                data = json.load(f)
            self.baseline_metrics = data.get("metrics")
            self.baseline_feature_stats = data.get("feature_stats")
            return True
        return False

    def _flush_predictions_log(self):
        if not self.predictions_log:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(
            self.log_dir, f"{self.model_name}_predictions_{timestamp}.json"
        )

        with open(filepath, "w") as f:
            json.dump(self.predictions_log, f, indent=2, default=str)

        self.predictions_log = []


if __name__ == "__main__":
    monitor = ModelMonitor("test_model", "model_logs")

    np.random.seed(42)
    y_true = np.random.poisson(15, 1000)
    y_pred = y_true + np.random.normal(0, 2, 1000)

    monitor.set_baseline(y_true, y_pred)

    for i in range(50):
        timestamp = datetime.now() - timedelta(hours=24 - i * 0.5)
        predicted = np.random.poisson(15)
        actual = np.random.poisson(15)
        monitor.log_prediction(timestamp, predicted, actual)

    print(monitor.generate_report())
