import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from demand_forecasting_model import CallDemandForecaster


def analyze_feature_importance(forecaster):
    print("=" * 80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)

    feature_df = forecaster.feature_df.copy()
    feature_cols = forecaster.feature_columns

    X = feature_df[feature_cols].fillna(0)
    y = feature_df["call_count"]

    X_scaled = forecaster.scaler.transform(X)

    print("\n" + "-" * 80)
    print("1. GRADIENT BOOSTING FEATURE IMPORTANCE (Built-in)")
    print("-" * 80)

    if "gradient_boosting" in forecaster.models:
        gb_model = forecaster.models["gradient_boosting"]
        gb_importance = pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": gb_model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)

        print("\nTop 20 Features (Gradient Boosting):")
        print(gb_importance.head(20).to_string(index=False))

        print("\nBottom 10 Features (potentially removable):")
        print(gb_importance.tail(10).to_string(index=False))

    print("\n" + "-" * 80)
    print("2. RANDOM FOREST FEATURE IMPORTANCE (Built-in)")
    print("-" * 80)

    if "random_forest" in forecaster.models:
        rf_model = forecaster.models["random_forest"]
        rf_importance = pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": rf_model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)

        print("\nTop 20 Features (Random Forest):")
        print(rf_importance.head(20).to_string(index=False))

    print("\n" + "-" * 80)
    print("3. PERMUTATION IMPORTANCE (Model-Agnostic)")
    print("-" * 80)
    print(
        "This measures how much model performance drops when each feature is shuffled."
    )

    split_idx = int(len(X) * 0.8)
    X_test = X_scaled[split_idx:]
    y_test = y.iloc[split_idx:]

    if "gradient_boosting" in forecaster.models:
        gb_model = forecaster.models["gradient_boosting"]
        perm_importance = permutation_importance(
            gb_model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=1
        )

        perm_df = pd.DataFrame(
            {
                "feature": feature_cols,
                "importance_mean": perm_importance.importances_mean,
                "importance_std": perm_importance.importances_std,
            }
        ).sort_values("importance_mean", ascending=False)

        print("\nTop 20 Features (Permutation Importance):")
        print(perm_df.head(20).to_string(index=False))

        print(
            "\nFeatures with NEGATIVE importance (removing them might HELP):"
        )
        negative_features = perm_df[perm_df["importance_mean"] < 0]
        if len(negative_features) > 0:
            print(negative_features.to_string(index=False))
        else:
            print("None found.")

    print("\n" + "-" * 80)
    print("4. CORRELATION WITH TARGET")
    print("-" * 80)

    correlations = X.corrwith(y).abs().sort_values(ascending=False)
    corr_df = pd.DataFrame(
        {"feature": correlations.index, "correlation": correlations.values}
    )

    print("\nTop 20 Features by Correlation with Call Count:")
    print(corr_df.head(20).to_string(index=False))

    print("\nBottom 10 Features by Correlation (low predictive value):")
    print(corr_df.tail(10).to_string(index=False))

    print("\n" + "-" * 80)
    print("5. MUTUAL INFORMATION (Non-linear Relationships)")
    print("-" * 80)

    mi_scores = mutual_info_regression(X_scaled, y, random_state=42)
    mi_df = pd.DataFrame(
        {"feature": feature_cols, "mutual_info": mi_scores}
    ).sort_values("mutual_info", ascending=False)

    print("\nTop 20 Features by Mutual Information:")
    print(mi_df.head(20).to_string(index=False))

    print("\n" + "-" * 80)
    print("6. LASSO FEATURE SELECTION (L1 Regularization)")
    print("-" * 80)
    print("Lasso automatically sets unimportant feature coefficients to zero.")

    lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
    lasso.fit(X_scaled, y)

    lasso_coef = pd.DataFrame(
        {"feature": feature_cols, "coefficient": np.abs(lasso.coef_)}
    ).sort_values("coefficient", ascending=False)

    non_zero_features = lasso_coef[lasso_coef["coefficient"] > 0]
    zero_features = lasso_coef[lasso_coef["coefficient"] == 0]

    print(f"\nFeatures SELECTED by Lasso ({len(non_zero_features)}):")
    print(non_zero_features.head(30).to_string(index=False))

    print(f"\nFeatures ELIMINATED by Lasso ({len(zero_features)}):")
    if len(zero_features) > 0:
        print(zero_features["feature"].tolist())
    else:
        print("None - all features retained.")

    print("\n" + "-" * 80)
    print("7. FEATURE GROUP ANALYSIS")
    print("-" * 80)

    feature_groups = {
        "Basic Temporal": [
            "hour",
            "minute",
            "day_of_week",
            "day_of_month",
            "month",
            "week_of_year",
            "quarter",
            "day_of_year",
        ],
        "Binary Flags": [
            "is_weekend",
            "is_business_hours",
            "is_morning_peak",
            "is_afternoon_peak",
            "is_lunch_hour",
            "is_open",
            "is_early_morning",
            "is_monday",
            "is_friday",
        ],
        "Tax Features": [
            "is_tax_season",
            "is_tax_deadline",
            "is_tax_deadline_week",
            "is_extension_deadline",
            "is_year_end",
            "days_to_tax_deadline",
            "tax_urgency",
            "is_holiday",
            "is_tax_important",
            "is_day_before_holiday",
            "is_day_after_holiday",
        ],
        "Cyclical": [
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "doy_sin",
            "doy_cos",
        ],
        "Lag Features": [
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_4",
            "lag_48",
            "lag_96",
            "lag_336",
            "lag_672",
            "lag_same_time_yesterday",
            "lag_same_time_last_week",
        ],
        "Rolling Stats": [f for f in feature_cols if "rolling_" in f],
        "EWM & Trend": [
            "ewm_mean_12",
            "ewm_mean_48",
            "hourly_trend",
            "daily_trend",
        ],
        "Other": ["time_slot"],
    }

    if "gradient_boosting" in forecaster.models:
        gb_importance_dict = dict(
            zip(
                feature_cols,
                forecaster.models["gradient_boosting"].feature_importances_,
            )
        )

        print("\nImportance by Feature Group:")
        group_importance = {}
        for group_name, features in feature_groups.items():
            existing_features = [
                f for f in features if f in gb_importance_dict
            ]
            if existing_features:
                total_importance = sum(
                    gb_importance_dict[f] for f in existing_features
                )
                group_importance[group_name] = total_importance

        for group, importance in sorted(
            group_importance.items(), key=lambda x: x[1], reverse=True
        ):
            print(f"  {group}: {importance:.4f}")

    return {
        "gb_importance": gb_importance
        if "gradient_boosting" in forecaster.models
        else None,
        "rf_importance": rf_importance
        if "random_forest" in forecaster.models
        else None,
        "permutation_importance": perm_df
        if "gradient_boosting" in forecaster.models
        else None,
        "correlation": corr_df,
        "mutual_info": mi_df,
        "lasso_selected": non_zero_features,
        "lasso_eliminated": zero_features,
    }


def compare_feature_sets(forecaster):
    print("\n" + "=" * 80)
    print("COMPARING DIFFERENT FEATURE SETS")
    print("=" * 80)

    feature_df = forecaster.feature_df.copy()
    all_features = forecaster.feature_columns

    y = feature_df["call_count"]

    minimal_features = [
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "is_open",
        "is_tax_season",
        "is_tax_deadline",
        "days_to_tax_deadline",
        "lag_48",
        "lag_336",
        "rolling_mean_48",
        "rolling_mean_336",
    ]
    minimal_features = [f for f in minimal_features if f in all_features]

    moderate_features = minimal_features + [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_morning_peak",
        "is_afternoon_peak",
        "is_tax_deadline_week",
        "lag_1",
        "lag_4",
        "lag_96",
        "rolling_std_48",
        "rolling_max_48",
        "ewm_mean_48",
        "hourly_trend",
        "daily_trend",
    ]
    moderate_features = [f for f in moderate_features if f in all_features]
    moderate_features = list(set(moderate_features))

    feature_sets = {
        "Minimal (12 features)": minimal_features,
        "Moderate (30 features)": moderate_features,
        "Full (70+ features)": all_features,
    }

    results = []
    StandardScaler()

    split_idx = int(len(feature_df) * 0.8)

    for name, features in feature_sets.items():
        X = feature_df[features].fillna(0)

        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        scaler_temp = StandardScaler()
        X_train_scaled = scaler_temp.fit_transform(X_train)
        X_test_scaled = scaler_temp.transform(X_test)

        model = GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
        )
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        y_pred = np.maximum(y_pred, 0)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        results.append(
            {
                "Feature Set": name,
                "Num Features": len(features),
                "Test MAE": mae,
                "Test RMSE": rmse,
                "Test R2": r2,
            }
        )

        print(f"\n{name}:")
        print(f"  Features: {len(features)}")
        print(f"  Test MAE: {mae:.4f}")
        print(f"  Test RMSE: {rmse:.4f}")
        print(f"  Test R2: {r2:.4f}")

    results_df = pd.DataFrame(results)

    print("\n" + "-" * 80)
    print("SUMMARY COMPARISON")
    print("-" * 80)
    print(results_df.to_string(index=False))

    print("\n" + "-" * 80)
    print("RECOMMENDATION")
    print("-" * 80)

    full_r2 = results_df[results_df["Feature Set"].str.contains("Full")][
        "Test R2"
    ].values[0]

    for _, row in results_df.iterrows():
        if "Full" not in row["Feature Set"]:
            r2_diff = full_r2 - row["Test R2"]
            if r2_diff < 0.01:
                print(
                    f"\n✓ {row['Feature Set']} achieves similar performance!"
                )
                print(f"  R2 difference: {r2_diff:.4f}")
                print(
                    f"  Feature reduction: {70 - row['Num Features']} fewer features"
                )

    return results_df, feature_sets


def cross_validation_analysis(forecaster):
    print("\n" + "=" * 80)
    print("TIME SERIES CROSS-VALIDATION")
    print("=" * 80)

    feature_df = forecaster.feature_df.copy()
    feature_cols = forecaster.feature_columns

    X = feature_df[feature_cols].fillna(0)
    y = feature_df["call_count"]

    X_scaled = forecaster.scaler.transform(X)

    tscv = TimeSeriesSplit(n_splits=5)

    models = {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=1
        ),
        "Ridge": Ridge(alpha=1.0),
    }

    print("\nCross-Validation Results (5-fold Time Series Split):")
    print("-" * 60)

    cv_results = []
    for name, model in models.items():
        scores = cross_val_score(
            model, X_scaled, y, cv=tscv, scoring="neg_mean_absolute_error"
        )
        mae_scores = -scores

        cv_results.append(
            {
                "Model": name,
                "Mean MAE": mae_scores.mean(),
                "Std MAE": mae_scores.std(),
                "Min MAE": mae_scores.min(),
                "Max MAE": mae_scores.max(),
            }
        )

        print(f"\n{name}:")
        print(
            f"  Mean MAE: {mae_scores.mean():.4f} (+/- {mae_scores.std():.4f})"
        )
        print(f"  Fold MAEs: {[f'{m:.4f}' for m in mae_scores]}")

    return pd.DataFrame(cv_results)


def suggest_optimal_features(importance_results):
    print("\n" + "=" * 80)
    print("OPTIMAL FEATURE SET RECOMMENDATION")
    print("=" * 80)

    gb_top = (
        set(importance_results["gb_importance"].head(25)["feature"].tolist())
        if importance_results["gb_importance"] is not None
        else set()
    )
    perm_top = (
        set(
            importance_results["permutation_importance"]
            .head(25)["feature"]
            .tolist()
        )
        if importance_results["permutation_importance"] is not None
        else set()
    )
    mi_top = set(
        importance_results["mutual_info"].head(25)["feature"].tolist()
    )
    lasso_selected = set(
        importance_results["lasso_selected"]["feature"].tolist()
    )

    consensus_features = gb_top & perm_top & mi_top

    strong_features = (
        (gb_top & perm_top) | (gb_top & mi_top) | (perm_top & mi_top)
    )
    strong_features = strong_features & lasso_selected

    print(f"\nFeatures selected by ALL methods ({len(consensus_features)}):")
    print(sorted(consensus_features))

    print(
        f"\nFeatures selected by MAJORITY of methods ({len(strong_features)}):"
    )
    print(sorted(strong_features))

    recommended = list(strong_features)

    essential = [
        "hour",
        "day_of_week",
        "month",
        "is_open",
        "is_tax_season",
        "lag_48",
        "rolling_mean_48",
    ]
    for f in essential:
        if f not in recommended:
            recommended.append(f)

    print("\n" + "-" * 80)
    print(f"RECOMMENDED FEATURE SET ({len(recommended)} features):")
    print("-" * 80)

    categories = {
        "Temporal": [
            f
            for f in recommended
            if f
            in [
                "hour",
                "minute",
                "day_of_week",
                "day_of_month",
                "month",
                "week_of_year",
                "quarter",
                "day_of_year",
                "time_slot",
            ]
        ],
        "Binary": [f for f in recommended if f.startswith("is_")],
        "Tax": [f for f in recommended if "tax" in f or "holiday" in f],
        "Cyclical": [f for f in recommended if "_sin" in f or "_cos" in f],
        "Lag": [f for f in recommended if f.startswith("lag_")],
        "Rolling": [
            f
            for f in recommended
            if "rolling_" in f or "ewm_" in f or "trend" in f
        ],
    }

    for cat, features in categories.items():
        if features:
            print(f"\n{cat}: {features}")

    return recommended


def main():
    print("Loading trained model...")
    forecaster = CallDemandForecaster()
    forecaster.load_model("demand_forecast_model.pkl")

    importance_results = analyze_feature_importance(forecaster)

    comparison_df, feature_sets = compare_feature_sets(forecaster)

    cross_validation_analysis(forecaster)

    suggest_optimal_features(importance_results)

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print("""
Key Findings:
1. Feature importance varies by method, but lag and rolling features consistently rank high
2. Many features have near-zero importance and could be removed
3. A reduced feature set may perform nearly as well as the full set

Next Steps:
1. Consider using the recommended feature set for a simpler model
2. Monitor if simpler model generalizes better to new data
3. Re-run analysis periodically as data patterns change
    """)


if __name__ == "__main__":
    main()
