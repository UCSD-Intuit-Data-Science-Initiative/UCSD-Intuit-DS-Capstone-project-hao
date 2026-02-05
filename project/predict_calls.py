import sys
from datetime import datetime

from demand_forecasting_model import CallDemandForecaster


def main():
    forecaster = CallDemandForecaster()
    forecaster.load_model("demand_forecast_model.pkl")

    if len(sys.argv) < 2:
        print("Usage:")
        print(
            "  python predict_calls.py <date>           - Predict all 30-min intervals for a day"
        )
        print(
            "  python predict_calls.py <datetime>       - Predict a single 30-min interval"
        )
        print()
        print("Examples:")
        print("  python predict_calls.py 2025-04-15")
        print("  python predict_calls.py '2025-04-15 10:30:00'")
        print()
        print("Running demo with April 15, 2025...")
        print()
        forecaster.predict_day("2025-04-15")
        return

    date_input = sys.argv[1]

    try:
        parsed = datetime.strptime(date_input, "%Y-%m-%d %H:%M:%S")
        prediction = forecaster.predict_single_interval(date_input)
        interval_start = parsed.replace(
            minute=(parsed.minute // 30) * 30, second=0
        )
        print(
            f"Predicted calls for {interval_start.strftime('%Y-%m-%d %H:%M')}: {prediction}"
        )
    except ValueError:
        try:
            datetime.strptime(date_input, "%Y-%m-%d")
            forecaster.predict_day(date_input)
        except ValueError:
            print(f"Invalid date format: {date_input}")
            print(
                "Use YYYY-MM-DD for a full day or 'YYYY-MM-DD HH:MM:SS' for a specific interval"
            )


if __name__ == "__main__":
    main()
