import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

from demand_forecasting_model import CallDemandForecaster
from multi_horizon_forecaster import MultiHorizonForecaster


def backtest_models(data_path):
    print("=" * 80)
    print("BACKTESTING: SINGLE vs MULTI-HORIZON MODELS")
    print("=" * 80)

    print("\nLoading full dataset...")
    raw_data = pd.read_csv(data_path)
    raw_data["Call start"] = pd.to_datetime(raw_data["Start time"])

    raw_data["interval_start"] = raw_data["Call start"].dt.floor("30min")
    actual_counts = (
        raw_data.groupby("interval_start")
        .size()
        .reset_index(name="actual_calls")
    )

    full_range = pd.date_range(
        start=actual_counts["interval_start"].min(),
        end=actual_counts["interval_start"].max(),
        freq="30min",
    )
    full_df = pd.DataFrame({"interval_start": full_range})
    actual_counts = full_df.merge(
        actual_counts, on="interval_start", how="left"
    )
    actual_counts["actual_calls"] = actual_counts["actual_calls"].fillna(0)
    actual_counts = actual_counts.sort_values("interval_start").reset_index(
        drop=True
    )

    total_intervals = len(actual_counts)
    train_end_idx = int(total_intervals * 0.7)

    train_data = actual_counts.iloc[:train_end_idx].copy()
    test_data = actual_counts.iloc[train_end_idx:].copy()

    train_end_date = train_data["interval_start"].max()
    test_start_date = test_data["interval_start"].min()
    test_end_date = test_data["interval_start"].max()

    print("\nData split:")
    print(
        f"  Training: {train_data['interval_start'].min()} to {train_end_date}"
    )
    print(f"  Testing:  {test_start_date} to {test_end_date}")
    print(f"  Training intervals: {len(train_data)}")
    print(f"  Testing intervals: {len(test_data)}")

    train_csv_path = "/tmp/train_data.csv"
    raw_data_train = raw_data[raw_data["interval_start"] <= train_end_date]
    raw_data_train.to_csv(train_csv_path, index=False)

    print("\n" + "-" * 80)
    print("Training SINGLE model on training data...")
    print("-" * 80)
    single_model = CallDemandForecaster()
    single_model.train(train_csv_path)

    print("\n" + "-" * 80)
    print("Training MULTI-HORIZON model on training data...")
    print("-" * 80)
    multi_model = MultiHorizonForecaster()
    multi_model.train(train_csv_path)

    horizons = {
        "1_day": 48,
        "1_week": 336,
        "2_weeks": 672,
        "1_month": 1440,
        "3_months": 4320,
    }

    results = {}

    print("\n" + "=" * 80)
    print("EVALUATION BY FORECAST HORIZON")
    print("=" * 80)

    for horizon_name, intervals_ahead in horizons.items():
        print(f"\n--- {horizon_name.replace('_', ' ').upper()} AHEAD ---")

        test_subset = test_data[
            (test_data.index >= train_end_idx + intervals_ahead - 48)
            & (test_data.index < train_end_idx + intervals_ahead + 48)
        ].copy()

        if len(test_subset) == 0:
            print(f"  Not enough test data for {horizon_name} ahead")
            continue

        test_subset = test_subset[test_subset["actual_calls"] > 0]

        if len(test_subset) == 0:
            print(f"  No business hours in test range for {horizon_name}")
            continue

        single_preds = []
        multi_preds = []
        multi_combined_preds = []
        actuals = []

        for _, row in test_subset.iterrows():
            target_dt = row["interval_start"]
            actual = row["actual_calls"]

            try:
                single_pred = single_model.predict_single_interval(target_dt)
            except:
                single_pred = 0

            try:
                multi_pred = multi_model.predict_single(target_dt)
            except:
                multi_pred = 0

            try:
                multi_combined = multi_model.predict_combined(target_dt)
            except:
                multi_combined = 0

            single_preds.append(single_pred)
            multi_preds.append(multi_pred)
            multi_combined_preds.append(multi_combined)
            actuals.append(actual)

        single_mae = mean_absolute_error(actuals, single_preds)
        multi_mae = mean_absolute_error(actuals, multi_preds)
        combined_mae = mean_absolute_error(actuals, multi_combined_preds)

        single_rmse = np.sqrt(mean_squared_error(actuals, single_preds))
        multi_rmse = np.sqrt(mean_squared_error(actuals, multi_preds))
        combined_rmse = np.sqrt(
            mean_squared_error(actuals, multi_combined_preds)
        )

        actuals_np = np.array(actuals)
        single_mape = (
            np.mean(
                np.abs(np.array(single_preds) - actuals_np)
                / np.maximum(actuals_np, 1)
            )
            * 100
        )
        multi_mape = (
            np.mean(
                np.abs(np.array(multi_preds) - actuals_np)
                / np.maximum(actuals_np, 1)
            )
            * 100
        )
        combined_mape = (
            np.mean(
                np.abs(np.array(multi_combined_preds) - actuals_np)
                / np.maximum(actuals_np, 1)
            )
            * 100
        )

        results[horizon_name] = {
            "single_mae": single_mae,
            "multi_mae": multi_mae,
            "combined_mae": combined_mae,
            "single_rmse": single_rmse,
            "multi_rmse": multi_rmse,
            "combined_rmse": combined_rmse,
            "single_mape": single_mape,
            "multi_mape": multi_mape,
            "combined_mape": combined_mape,
            "n_samples": len(actuals),
        }

        print(f"\n  Samples tested: {len(actuals)}")
        print("\n  MAE (Mean Absolute Error):")
        print(f"    Single Model:     {single_mae:.2f} calls")
        print(f"    Multi-Horizon:    {multi_mae:.2f} calls")
        print(f"    Combined:         {combined_mae:.2f} calls")

        print("\n  MAPE (Mean Absolute Percentage Error):")
        print(f"    Single Model:     {single_mape:.1f}%")
        print(f"    Multi-Horizon:    {multi_mape:.1f}%")
        print(f"    Combined:         {combined_mape:.1f}%")

        best_model = (
            "Single"
            if single_mae <= min(multi_mae, combined_mae)
            else ("Multi" if multi_mae <= combined_mae else "Combined")
        )
        improvement = (
            ((single_mae - min(multi_mae, combined_mae)) / single_mae * 100)
            if single_mae > 0
            else 0
        )

        if best_model != "Single" and improvement > 0:
            print(
                f"\n  Winner: {best_model} ({improvement:.1f}% better than Single)"
            )
        elif best_model == "Single":
            print("\n  Winner: Single Model")

    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)

    print(
        "\n{:<15} {:>12} {:>12} {:>12} {:>10}".format(
            "Horizon", "Single MAE", "Multi MAE", "Combined MAE", "Winner"
        )
    )
    print("-" * 65)

    for horizon_name, metrics in results.items():
        single = metrics["single_mae"]
        multi = metrics["multi_mae"]
        combined = metrics["combined_mae"]

        if single <= min(multi, combined):
            winner = "Single"
        elif multi <= combined:
            winner = "Multi"
        else:
            winner = "Combined"

        print(
            "{:<15} {:>12.2f} {:>12.2f} {:>12.2f} {:>10}".format(
                horizon_name, single, multi, combined, winner
            )
        )

    print("\n" + "=" * 80)
    print("KEY INSIGHTS")
    print("=" * 80)

    short_term = ["1_day", "1_week"]
    long_term = ["1_month", "3_months"]

    short_term_single_avg = np.mean(
        [results[h]["single_mae"] for h in short_term if h in results]
    )
    short_term_multi_avg = np.mean(
        [results[h]["multi_mae"] for h in short_term if h in results]
    )

    long_term_single_avg = np.mean(
        [results[h]["single_mae"] for h in long_term if h in results]
    )
    long_term_multi_avg = np.mean(
        [results[h]["multi_mae"] for h in long_term if h in results]
    )

    print(f"""
Short-term Forecasts (1 day - 1 week):
  - Single Model avg MAE: {short_term_single_avg:.2f}
  - Multi-Horizon avg MAE: {short_term_multi_avg:.2f}
  - Better approach: {'Single' if short_term_single_avg < short_term_multi_avg else 'Multi-Horizon'}

Long-term Forecasts (1 month - 3 months):
  - Single Model avg MAE: {long_term_single_avg:.2f}
  - Multi-Horizon avg MAE: {long_term_multi_avg:.2f}
  - Better approach: {'Single' if long_term_single_avg < long_term_multi_avg else 'Multi-Horizon'}

RECOMMENDATION:
""")

    if (
        long_term_multi_avg < long_term_single_avg
        and short_term_single_avg <= short_term_multi_avg
    ):
        print("  Use HYBRID approach:")
        print("  - Single model for short-term (< 1 week)")
        print("  - Multi-horizon for long-term (> 1 week)")
    elif (
        short_term_multi_avg < short_term_single_avg
        and long_term_multi_avg < long_term_single_avg
    ):
        print("  Use MULTI-HORIZON approach for all forecasts")
    else:
        print("  Use SINGLE MODEL approach (current implementation)")
        print(
            "  The multi-horizon approach doesn't show clear benefits with this data."
        )

    return results


if __name__ == "__main__":
    results = backtest_models("mock_intuit_2year_data.csv")
