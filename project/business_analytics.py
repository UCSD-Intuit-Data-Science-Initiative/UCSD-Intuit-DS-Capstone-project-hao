import warnings
from typing import Dict

import pandas as pd

warnings.filterwarnings("ignore")


class BusinessAnalytics:
    def __init__(self, data_path: str):
        self.df = pd.read_csv(data_path)
        self._preprocess()

    def _preprocess(self):
        self.df["Arrival time"] = pd.to_datetime(
            self.df["Arrival time"], format="%m/%d/%Y %H:%M:%S"
        )
        self.df["Date"] = pd.to_datetime(self.df["Date"], format="%m/%d/%Y")
        self.df["hour"] = self.df["Arrival time"].dt.hour
        self.df["day_of_week"] = self.df["Arrival time"].dt.dayofweek
        self.df["month"] = self.df["Arrival time"].dt.month
        self.df["is_abandoned"] = self.df["Resolution outcome"] == "Abandoned"
        self.df["is_transferred"] = self.df["Transfer Flag"] == "Yes"
        self.df["is_fcr"] = self.df["First Call Resolution"] == "Yes"
        self.df["is_repeat_caller"] = (
            self.df["Customer History / Contact history"] > 0
        )

    def get_product_analysis(self) -> pd.DataFrame:
        product_stats = (
            self.df.groupby("Product group")
            .agg(
                {
                    "Session ID / Contact ID": "count",
                    "DURATION OF CALL": "mean",
                    "Hold time during call": "mean",
                    "is_abandoned": "mean",
                    "is_transferred": "mean",
                    "is_fcr": "mean",
                    "Satisfaction score given from customers": "mean",
                }
            )
            .round(2)
        )

        product_stats.columns = [
            "Total Calls",
            "Avg Handle Time (s)",
            "Avg Hold Time (s)",
            "Abandonment Rate",
            "Transfer Rate",
            "FCR Rate",
            "Avg CSAT",
        ]

        product_stats["Abandonment Rate"] = (
            product_stats["Abandonment Rate"] * 100
        ).round(1)
        product_stats["Transfer Rate"] = (
            product_stats["Transfer Rate"] * 100
        ).round(1)
        product_stats["FCR Rate"] = (product_stats["FCR Rate"] * 100).round(1)

        return product_stats

    def get_skill_demand_by_time(
        self, interval_minutes: int = 30
    ) -> pd.DataFrame:
        self.df["interval"] = self.df["Arrival time"].dt.floor(
            f"{interval_minutes}min"
        )

        skill_demand = (
            self.df.groupby(["interval", "Product group"])
            .size()
            .unstack(fill_value=0)
        )
        skill_demand = skill_demand.reset_index()
        skill_demand["hour"] = skill_demand["interval"].dt.hour
        skill_demand["day_of_week"] = skill_demand["interval"].dt.dayofweek

        return skill_demand

    def get_expert_performance(self) -> pd.DataFrame:
        expert_stats = (
            self.df.groupby("Expert ID")
            .agg(
                {
                    "Session ID / Contact ID": "count",
                    "DURATION OF CALL": "mean",
                    "is_abandoned": "mean",
                    "is_transferred": "mean",
                    "is_fcr": "mean",
                    "Satisfaction score given from customers": "mean",
                    "Resolution Rate By expert": "first",
                    "Skill certifications": "first",
                }
            )
            .round(2)
        )

        expert_stats.columns = [
            "Total Calls",
            "Avg Handle Time",
            "Abandonment Rate",
            "Transfer Rate",
            "FCR Rate",
            "Avg CSAT",
            "Resolution Rate",
            "Skill",
        ]

        expert_stats["Abandonment Rate"] = (
            expert_stats["Abandonment Rate"] * 100
        ).round(1)
        expert_stats["Transfer Rate"] = (
            expert_stats["Transfer Rate"] * 100
        ).round(1)
        expert_stats["FCR Rate"] = (expert_stats["FCR Rate"] * 100).round(1)

        expert_stats["Performance Score"] = (
            expert_stats["FCR Rate"] * 0.3
            + expert_stats["Avg CSAT"] * 20 * 0.3
            + (100 - expert_stats["Transfer Rate"]) * 0.2
            + (100 - expert_stats["Abandonment Rate"]) * 0.2
        ).round(1)

        return expert_stats.sort_values("Performance Score", ascending=False)

    def get_repeat_caller_analysis(self) -> Dict:
        repeat_stats = {
            "total_calls": len(self.df),
            "unique_customers": self.df["Customer ID"].nunique(),
            "repeat_callers": self.df[self.df["is_repeat_caller"]][
                "Customer ID"
            ].nunique(),
            "repeat_call_rate": (
                self.df["is_repeat_caller"].mean() * 100
            ).round(1),
        }

        by_history = (
            self.df.groupby("Customer History / Contact history")
            .agg(
                {
                    "Session ID / Contact ID": "count",
                    "is_fcr": "mean",
                    "DURATION OF CALL": "mean",
                    "Satisfaction score given from customers": "mean",
                }
            )
            .round(2)
        )

        by_history.columns = [
            "Call Count",
            "FCR Rate",
            "Avg Handle Time",
            "Avg CSAT",
        ]
        by_history["FCR Rate"] = (by_history["FCR Rate"] * 100).round(1)

        repeat_stats["by_contact_history"] = by_history

        return repeat_stats

    def get_self_service_analysis(self) -> pd.DataFrame:
        ss_stats = (
            self.df.groupby("Self service attempts before calling")
            .agg(
                {
                    "Session ID / Contact ID": "count",
                    "DURATION OF CALL": "mean",
                    "is_fcr": "mean",
                    "is_transferred": "mean",
                    "Satisfaction score given from customers": "mean",
                }
            )
            .round(2)
        )

        ss_stats.columns = [
            "Call Count",
            "Avg Handle Time",
            "FCR Rate",
            "Transfer Rate",
            "Avg CSAT",
        ]
        ss_stats["FCR Rate"] = (ss_stats["FCR Rate"] * 100).round(1)
        ss_stats["Transfer Rate"] = (ss_stats["Transfer Rate"] * 100).round(1)
        ss_stats["% of Total"] = (
            ss_stats["Call Count"] / ss_stats["Call Count"].sum() * 100
        ).round(1)

        return ss_stats

    def _get_no_selfservice_pct(self, ss_df: pd.DataFrame) -> float:
        if "None" in ss_df.index:
            return ss_df.loc["None", "% of Total"]
        for idx in ss_df.index:
            if "none" in str(idx).lower():
                return ss_df.loc[idx, "% of Total"]
        return 0.0

    def get_transfer_analysis(self) -> Dict:
        transferred = self.df[self.df["is_transferred"]]

        transfer_stats = {
            "total_transfers": len(transferred),
            "transfer_rate": (self.df["is_transferred"].mean() * 100).round(1),
            "avg_transfers_per_session": self.df[
                "Number of transfers in session"
            ]
            .mean()
            .round(2),
        }

        by_destination = (
            transferred.groupby("Transfer destination")
            .agg(
                {
                    "Session ID / Contact ID": "count",
                    "DURATION OF CALL": "mean",
                    "Satisfaction score given from customers": "mean",
                }
            )
            .round(2)
        )
        by_destination.columns = ["Count", "Avg Handle Time", "Avg CSAT"]
        by_destination["% of Transfers"] = (
            by_destination["Count"] / by_destination["Count"].sum() * 100
        ).round(1)

        transfer_stats["by_destination"] = by_destination

        by_skill = (
            self.df.groupby("Skill certifications")["is_transferred"].mean()
            * 100
        )
        transfer_stats["by_skill"] = by_skill.round(1).to_dict()

        by_product = (
            self.df.groupby("Product group")["is_transferred"].mean() * 100
        )
        transfer_stats["by_product"] = by_product.round(1).to_dict()

        return transfer_stats

    def get_demand_by_product_and_time(
        self, interval_minutes: int = 30
    ) -> pd.DataFrame:
        self.df["interval_start"] = self.df["Arrival time"].dt.floor(
            f"{interval_minutes}min"
        )

        demand = (
            self.df.groupby(["interval_start", "Product group"])
            .size()
            .unstack(fill_value=0)
        )
        demand["Total"] = demand.sum(axis=1)
        demand = demand.reset_index()

        demand["hour"] = demand["interval_start"].dt.hour
        demand["day_of_week"] = demand["interval_start"].dt.dayofweek
        demand["month"] = demand["interval_start"].dt.month

        return demand

    def get_skill_requirements(self) -> pd.DataFrame:
        skill_product = (
            pd.crosstab(
                self.df["Product group"],
                self.df["Skill certifications"],
                normalize="index",
            )
            * 100
        )

        return skill_product.round(1)

    def get_peak_analysis(self) -> Dict:
        hourly = self.df.groupby("hour").size()
        daily = self.df.groupby("day_of_week").size()
        monthly = self.df.groupby("month").size()

        return {
            "peak_hour": hourly.idxmax(),
            "peak_hour_calls": hourly.max(),
            "lowest_hour": hourly.idxmin(),
            "lowest_hour_calls": hourly.min(),
            "peak_day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][
                daily.idxmax()
            ],
            "peak_day_calls": daily.max(),
            "peak_month": monthly.idxmax(),
            "peak_month_calls": monthly.max(),
            "hourly_distribution": hourly.to_dict(),
            "daily_distribution": {
                ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i]: v
                for i, v in daily.items()
            },
            "monthly_distribution": monthly.to_dict(),
        }

    def calculate_potential_savings(self) -> Dict:
        total_calls = len(self.df)

        repeat_calls = self.df[
            self.df["Customer History / Contact history"] > 0
        ]
        repeat_call_count = len(repeat_calls)

        transferred_calls = self.df[self.df["is_transferred"]]
        transfer_count = len(transferred_calls)
        avg_extra_time_per_transfer = 120

        abandoned_calls = self.df[self.df["is_abandoned"]]
        abandon_count = len(abandoned_calls)

        ss_none = self.df[
            self.df["Self service attempts before calling"] == "None"
        ]
        no_ss_count = len(ss_none)

        avg_handle_time = self.df["DURATION OF CALL"].mean()

        savings = {
            "repeat_call_reduction": {
                "current_repeat_calls": repeat_call_count,
                "current_rate": f"{(repeat_call_count/total_calls*100):.1f}%",
                "if_reduced_by_10%": int(repeat_call_count * 0.1),
                "time_saved_hours": round(
                    repeat_call_count * 0.1 * avg_handle_time / 3600, 1
                ),
            },
            "transfer_reduction": {
                "current_transfers": transfer_count,
                "current_rate": f"{(transfer_count/total_calls*100):.1f}%",
                "if_reduced_by_20%": int(transfer_count * 0.2),
                "time_saved_hours": round(
                    transfer_count * 0.2 * avg_extra_time_per_transfer / 3600,
                    1,
                ),
            },
            "self_service_improvement": {
                "calls_without_self_service": no_ss_count,
                "current_rate": f"{(no_ss_count/total_calls*100):.1f}%",
                "if_10%_deflected": int(no_ss_count * 0.1),
                "time_saved_hours": round(
                    no_ss_count * 0.1 * avg_handle_time / 3600, 1
                ),
            },
            "abandonment_recovery": {
                "current_abandoned": abandon_count,
                "current_rate": f"{(abandon_count/total_calls*100):.1f}%",
                "potential_recovered": int(abandon_count * 0.5),
            },
        }

        return savings

    def generate_business_report(self) -> str:
        product = self.get_product_analysis()
        expert = self.get_expert_performance()
        repeat = self.get_repeat_caller_analysis()
        ss = self.get_self_service_analysis()
        transfer = self.get_transfer_analysis()
        peaks = self.get_peak_analysis()
        savings = self.calculate_potential_savings()

        report = f"""
================================================================================
                    CALL CENTER BUSINESS ANALYTICS REPORT
================================================================================

EXECUTIVE SUMMARY
-----------------
Total Calls Analyzed: {len(self.df):,}
Date Range: {self.df['Date'].min()} to {self.df['Date'].max()}
Unique Customers: {self.df['Customer ID'].nunique():,}
Unique Experts: {self.df['Expert ID'].nunique()}

KEY METRICS
-----------
Overall Abandonment Rate: {(self.df['is_abandoned'].mean()*100):.1f}%
Overall Transfer Rate: {(self.df['is_transferred'].mean()*100):.1f}%
First Call Resolution Rate: {(self.df['is_fcr'].mean()*100):.1f}%
Average Handle Time: {self.df['DURATION OF CALL'].mean():.0f} seconds
Average Customer Satisfaction: {self.df['Satisfaction score given from customers'].mean():.2f}/5.0

================================================================================
1. PRODUCT ANALYSIS
================================================================================
{product.to_string()}

INSIGHT: Compare metrics between TurboTax and QuickBooks to identify which
product line needs more support resources or process improvements.

================================================================================
2. PEAK DEMAND PATTERNS
================================================================================
Peak Hour: {peaks['peak_hour']}:00 ({peaks['peak_hour_calls']:,} calls)
Lowest Hour: {peaks['lowest_hour']}:00 ({peaks['lowest_hour_calls']:,} calls)
Peak Day: {peaks['peak_day']}
Peak Month: {peaks['peak_month']} ({peaks['peak_month_calls']:,} calls)

INSIGHT: Staff scheduling should prioritize coverage during peak hours.
Consider flex staffing for Month {peaks['peak_month']} (likely tax season).

================================================================================
3. EXPERT PERFORMANCE (Top 5 & Bottom 5)
================================================================================
TOP 5 PERFORMERS:
{expert.head().to_string()}

BOTTOM 5 PERFORMERS:
{expert.tail().to_string()}

INSIGHT: Top performers can mentor others. Bottom performers may need
additional training or reassignment.

================================================================================
4. REPEAT CALLER ANALYSIS
================================================================================
Repeat Call Rate: {repeat['repeat_call_rate']}%
Total Repeat Callers: {repeat['repeat_callers']:,}

By Contact History:
{repeat['by_contact_history'].to_string()}

INSIGHT: High repeat rates indicate unresolved issues. Focus on improving
first-call resolution to reduce call volume.

================================================================================
5. SELF-SERVICE ANALYSIS
================================================================================
{ss.to_string()}

INSIGHT: {self._get_no_selfservice_pct(ss):.1f}% of callers used NO self-service before calling.
Improving self-service could deflect significant call volume.

================================================================================
6. TRANSFER ANALYSIS
================================================================================
Overall Transfer Rate: {transfer['transfer_rate']}%
Average Transfers per Session: {transfer['avg_transfers_per_session']}

By Destination:
{transfer['by_destination'].to_string()}

By Skill Certification:
{transfer['by_skill']}

INSIGHT: Transfers add ~2 min to handle time. Better initial routing could
reduce transfers and improve customer experience.

================================================================================
7. POTENTIAL SAVINGS OPPORTUNITIES
================================================================================

A) REPEAT CALL REDUCTION
   Current: {savings['repeat_call_reduction']['current_repeat_calls']:,} repeat calls ({savings['repeat_call_reduction']['current_rate']})
   If reduced by 10%: Save {savings['repeat_call_reduction']['if_reduced_by_10%']:,} calls
   Time Saved: {savings['repeat_call_reduction']['time_saved_hours']} hours

B) TRANSFER REDUCTION
   Current: {savings['transfer_reduction']['current_transfers']:,} transfers ({savings['transfer_reduction']['current_rate']})
   If reduced by 20%: Save {savings['transfer_reduction']['if_reduced_by_20%']:,} transfers
   Time Saved: {savings['transfer_reduction']['time_saved_hours']} hours

C) SELF-SERVICE IMPROVEMENT
   Calls without self-service: {savings['self_service_improvement']['calls_without_self_service']:,} ({savings['self_service_improvement']['current_rate']})
   If 10% deflected to self-service: Save {savings['self_service_improvement']['if_10%_deflected']:,} calls
   Time Saved: {savings['self_service_improvement']['time_saved_hours']} hours

D) ABANDONMENT RECOVERY
   Current abandoned: {savings['abandonment_recovery']['current_abandoned']:,} ({savings['abandonment_recovery']['current_rate']})
   Potential to recover: {savings['abandonment_recovery']['potential_recovered']:,} customers

================================================================================
                              END OF REPORT
================================================================================
"""
        return report


def main():
    import os

    data_path = os.path.join(
        os.path.dirname(__file__), "mock_intuit_2year_data.csv"
    )

    analytics = BusinessAnalytics(data_path)

    report = analytics.generate_business_report()
    print(report)

    report_path = os.path.join(
        os.path.dirname(__file__), "business_analytics_report.txt"
    )
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
