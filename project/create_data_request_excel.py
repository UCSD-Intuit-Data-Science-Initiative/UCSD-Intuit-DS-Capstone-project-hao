import pandas as pd

data = {
    "Category": [],
    "Priority Tier": [],
    "Field Name": [],
    "Data Type": [],
    "Example Values": [],
    "What It Enables": [],
}

staffing_labor = [
    (
        "Expert_Hourly_Rate",
        "Decimal",
        "25.00, 35.50",
        "Labor cost calculations",
    ),
    (
        "Expert_Overtime_Rate",
        "Decimal",
        "37.50, 53.25",
        "Overtime cost modeling",
    ),
    (
        "Expert_Weekend_Rate",
        "Decimal",
        "30.00, 42.00",
        "Weekend premium costs",
    ),
    (
        "Expert_Tier_Level",
        "String",
        "Junior, Mid, Senior, Lead",
        "Tiered pay & skill matching",
    ),
    ("Expert_Hire_Date", "Date", "2022-03-15", "Experience-based analysis"),
    (
        "Expert_Department",
        "String",
        "TurboTax Support, QuickBooks Support",
        "Department-level staffing",
    ),
    (
        "Expert_Location",
        "String",
        "Austin, Tucson, Remote",
        "Location-based scheduling",
    ),
    ("Expert_Timezone", "String", "PST, EST, CST", "Follow-the-sun staffing"),
    (
        "Expert_Employment_Type",
        "String",
        "Full-time, Part-time, Contractor",
        "Workforce mix optimization",
    ),
    (
        "Expert_Max_Hours_Week",
        "Integer",
        "40, 20, 60",
        "Scheduling constraints",
    ),
]

for field, dtype, example, enables in staffing_labor:
    data["Category"].append("Staffing & Labor")
    data["Priority Tier"].append("Tier 7")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

schedule_availability = [
    (
        "Shift_Start_Time",
        "DateTime",
        "2024-01-15 08:00:00",
        "Actual shift scheduling",
    ),
    (
        "Shift_End_Time",
        "DateTime",
        "2024-01-15 17:00:00",
        "Shift duration analysis",
    ),
    (
        "Shift_Type",
        "String",
        "Morning, Afternoon, Night, Split",
        "Shift pattern optimization",
    ),
    (
        "Break_Start_Time",
        "DateTime",
        "2024-01-15 12:00:00",
        "Break scheduling",
    ),
    ("Break_Duration_Minutes", "Integer", "30, 60", "Capacity during breaks"),
    ("PTO_Flag", "Boolean", "True, False", "Absence planning"),
    (
        "Sick_Leave_Flag",
        "Boolean",
        "True, False",
        "Unplanned absence tracking",
    ),
    (
        "Training_Time_Minutes",
        "Integer",
        "60, 120",
        "Non-call time accounting",
    ),
    ("Meeting_Time_Minutes", "Integer", "30, 60", "Non-call time accounting"),
    (
        "Scheduled_vs_Actual_Hours",
        "Decimal",
        "8.0 vs 7.5",
        "Adherence tracking",
    ),
]

for field, dtype, example, enables in schedule_availability:
    data["Category"].append("Schedule & Availability")
    data["Priority Tier"].append("Tier 3")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

call_detail = [
    (
        "Call_Reason_L1",
        "String",
        "Billing, Technical, Account",
        "Top-level categorization",
    ),
    (
        "Call_Reason_L2",
        "String",
        "Password Reset, Refund Request",
        "Detailed issue routing",
    ),
    (
        "Call_Reason_L3",
        "String",
        "Forgot Password, Locked Account",
        "Granular analysis",
    ),
    (
        "Call_Complexity",
        "String",
        "Simple, Medium, Complex",
        "Handle time prediction",
    ),
    (
        "Call_Priority",
        "String",
        "Low, Medium, High, Urgent",
        "Queue prioritization",
    ),
    (
        "Call_Source",
        "String",
        "Website, App, Direct Dial",
        "Channel optimization",
    ),
    ("IVR_Path", "String", "1-2-3, 1-1-2", "IVR optimization"),
    ("IVR_Time_Seconds", "Integer", "45, 120", "Total customer effort"),
    (
        "Queue_Name",
        "String",
        "TurboTax_General, QB_Billing",
        "Multi-queue modeling",
    ),
    ("Queue_Wait_Time_Seconds", "Integer", "30, 180", "Wait time tracking"),
    (
        "After_Call_Work_Seconds",
        "Integer",
        "60, 180",
        "True capacity calculation",
    ),
    (
        "Wrap_Up_Code",
        "String",
        "Resolved, Escalated, Callback",
        "Disposition analysis",
    ),
]

for field, dtype, example, enables in call_detail:
    data["Category"].append("Call Detail")
    data["Priority Tier"].append("Tier 1")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

customer_data = [
    (
        "Customer_Tier",
        "String",
        "Free, Basic, Pro, Enterprise",
        "Tiered SLA optimization",
    ),
    (
        "Customer_Tenure_Months",
        "Integer",
        "6, 24, 60",
        "Loyalty-based service",
    ),
    (
        "Customer_LTV",
        "Decimal",
        "500.00, 5000.00",
        "High-value prioritization",
    ),
    (
        "Customer_Annual_Revenue",
        "Decimal",
        "99.00, 999.00",
        "Revenue impact analysis",
    ),
    (
        "Customer_Segment",
        "String",
        "Individual, Small Business, Enterprise",
        "Segment-specific staffing",
    ),
    (
        "Customer_Language",
        "String",
        "English, Spanish, French",
        "Language staffing needs",
    ),
    (
        "Customer_Region",
        "String",
        "West, Midwest, East",
        "Regional demand patterns",
    ),
    (
        "Customer_Churn_Risk",
        "Decimal",
        "0.15, 0.85",
        "Retention-focused routing",
    ),
    ("Customer_NPS_Score", "Integer", "1-10", "Satisfaction tracking"),
    ("Customer_Previous_NPS", "Integer", "1-10", "Trend analysis"),
]

for field, dtype, example, enables in customer_data:
    data["Category"].append("Customer Data")
    data["Priority Tier"].append("Tier 4")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

quality_outcome = [
    ("QA_Score", "Decimal", "85.5, 92.0", "Quality monitoring"),
    ("QA_Evaluator_ID", "String", "QA001, QA002", "Evaluator calibration"),
    (
        "Call_Recording_URL",
        "String",
        "s3://bucket/call123.mp3",
        "Quality review access",
    ),
    ("Survey_Sent", "Boolean", "True, False", "Survey response rates"),
    ("Survey_Responded", "Boolean", "True, False", "Response analysis"),
    ("Survey_CSAT", "Integer", "1-5", "Customer satisfaction"),
    ("Survey_NPS", "Integer", "0-10", "Net Promoter Score"),
    ("Survey_CES", "Integer", "1-7", "Customer Effort Score"),
    ("Survey_Comments", "Text", "Agent was helpful...", "Sentiment analysis"),
    (
        "Issue_Actually_Resolved",
        "Boolean",
        "True, False",
        "Verified resolution",
    ),
    ("Callback_Within_24h", "Boolean", "True, False", "True FCR measurement"),
    ("Callback_Within_7d", "Boolean", "True, False", "Extended FCR"),
    ("Escalation_Flag", "Boolean", "True, False", "Escalation tracking"),
    ("Complaint_Flag", "Boolean", "True, False", "Complaint analysis"),
]

for field, dtype, example, enables in quality_outcome:
    data["Category"].append("Quality & Outcome")
    data["Priority Tier"].append("Tier 5")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

financial_cost = [
    ("Cost_Per_Call", "Decimal", "8.50, 12.00", "Unit cost analysis"),
    ("Revenue_Per_Call", "Decimal", "15.00, 25.00", "Revenue attribution"),
    ("Cost_Per_Minute", "Decimal", "0.75, 1.20", "Time-based costing"),
    ("Telephony_Cost", "Decimal", "0.02/min", "Infrastructure costs"),
    ("Cost_Center_Code", "String", "CC001, CC002", "Budget allocation"),
    ("Budget_Amount", "Decimal", "500000.00", "Budget constraints"),
    ("Upsell_Flag", "Boolean", "True, False", "Sales opportunity"),
    ("Upsell_Revenue", "Decimal", "50.00, 200.00", "Revenue generation"),
    ("Save_Attempt_Flag", "Boolean", "True, False", "Retention effort"),
    ("Save_Successful", "Boolean", "True, False", "Retention success"),
    (
        "Cancellation_Prevented_Revenue",
        "Decimal",
        "99.00, 999.00",
        "Retention value",
    ),
]

for field, dtype, example, enables in financial_cost:
    data["Category"].append("Financial & Cost")
    data["Priority Tier"].append("Tier 2")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

external_contextual = [
    (
        "Marketing_Campaign_ID",
        "String",
        "CAMP001, PROMO_TAX2024",
        "Campaign impact on volume",
    ),
    (
        "Marketing_Campaign_Start",
        "Date",
        "2024-01-15",
        "Volume spike prediction",
    ),
    (
        "Product_Release_Date",
        "Date",
        "2024-01-20",
        "New release volume spikes",
    ),
    ("Known_Outage_Flag", "Boolean", "True, False", "Outage volume spikes"),
    ("Outage_Start_Time", "DateTime", "2024-01-15 10:00:00", "Outage impact"),
    (
        "Outage_End_Time",
        "DateTime",
        "2024-01-15 14:00:00",
        "Recovery patterns",
    ),
    ("Holiday_Flag", "Boolean", "True, False", "Holiday volume patterns"),
    (
        "Holiday_Name",
        "String",
        "Christmas, Thanksgiving",
        "Holiday-specific patterns",
    ),
    ("Weather_Condition", "String", "Snow, Normal", "Weather impact"),
    ("Competitor_Event", "String", "H&R Block Promo", "Competitive response"),
]

for field, dtype, example, enables in external_contextual:
    data["Category"].append("External / Contextual")
    data["Priority Tier"].append("Tier 8")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

multi_channel = [
    (
        "Channel_Type",
        "String",
        "Phone, Chat, Email, Social",
        "Multi-channel optimization",
    ),
    ("Chat_Concurrent_Count", "Integer", "1, 2, 3", "Blended agent capacity"),
    (
        "Email_Response_Time_Hours",
        "Decimal",
        "2.5, 24.0",
        "Email SLA tracking",
    ),
    (
        "Social_Platform",
        "String",
        "Twitter, Facebook",
        "Social channel analysis",
    ),
    ("Channel_Preference", "String", "Phone, Chat", "Customer preference"),
    (
        "Channel_Switch_Flag",
        "Boolean",
        "True, False",
        "Cross-channel journeys",
    ),
    ("Previous_Channel", "String", "Chat, Email", "Escalation from digital"),
    (
        "Digital_Interaction_Count",
        "Integer",
        "0, 3, 5",
        "Digital touchpoint tracking",
    ),
]

for field, dtype, example, enables in multi_channel:
    data["Category"].append("Multi-Channel")
    data["Priority Tier"].append("Tier 9")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

forecasting_input = [
    ("Forecast_Date", "Date", "2024-04-15", "Historical forecasts"),
    (
        "Forecasted_Volume",
        "Integer",
        "500, 1200",
        "Forecast accuracy tracking",
    ),
    ("Actual_Volume", "Integer", "520, 1150", "Forecast vs actual"),
    ("Forecast_Model_Version", "String", "v1.0, v2.1", "Model comparison"),
    (
        "Special_Event_Flag",
        "Boolean",
        "True, False",
        "Event-based adjustments",
    ),
    (
        "Special_Event_Name",
        "String",
        "Tax Deadline, Product Launch",
        "Event categorization",
    ),
    (
        "Expected_Volume_Multiplier",
        "Decimal",
        "1.5, 3.0",
        "Event impact factors",
    ),
]

for field, dtype, example, enables in forecasting_input:
    data["Category"].append("Forecasting Input")
    data["Priority Tier"].append("Tier 10")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

expert_skill = [
    ("Skill_Name", "String", "TurboTax_Basic, QB_Payroll", "Skill inventory"),
    (
        "Skill_Level",
        "String",
        "Beginner, Intermediate, Expert",
        "Skill proficiency",
    ),
    ("Skill_Certification_Date", "Date", "2023-06-15", "Skill currency"),
    ("Skill_Expiry_Date", "Date", "2024-06-15", "Recertification needs"),
    ("Training_Course_ID", "String", "TRN001, TRN002", "Training tracking"),
    ("Training_Completion_Date", "Date", "2023-07-20", "Training history"),
    ("Training_Score", "Decimal", "85.0, 95.0", "Training effectiveness"),
    ("Mentor_Expert_ID", "String", "EXP001", "Mentorship tracking"),
    (
        "Languages_Spoken",
        "String",
        "English, Spanish, Mandarin",
        "Language capabilities",
    ),
    (
        "Language_Proficiency",
        "String",
        "Native, Fluent, Basic",
        "Language skill level",
    ),
]

for field, dtype, example, enables in expert_skill:
    data["Category"].append("Expert Skill & Training")
    data["Priority Tier"].append("Tier 6")
    data["Field Name"].append(field)
    data["Data Type"].append(dtype)
    data["Example Values"].append(example)
    data["What It Enables"].append(enables)

df = pd.DataFrame(data)

tier_order = [
    "Tier 1",
    "Tier 2",
    "Tier 3",
    "Tier 4",
    "Tier 5",
    "Tier 6",
    "Tier 7",
    "Tier 8",
    "Tier 9",
    "Tier 10",
]
df["Priority Tier"] = pd.Categorical(
    df["Priority Tier"], categories=tier_order, ordered=True
)
df = df.sort_values(["Priority Tier", "Category", "Field Name"])

summary_data = {
    "Priority Tier": [],
    "Category": [],
    "Number of Fields": [],
    "Impact Description": [],
}

tier_impacts = {
    "Tier 1": "Enables smart routing & accurate forecasting",
    "Tier 2": "Enables ROI analysis & cost optimization",
    "Tier 3": "Enables real shift scheduling",
    "Tier 4": "Enables tiered service & prioritization",
    "Tier 5": "Enables quality-driven optimization",
    "Tier 6": "Enables skill-based routing",
    "Tier 7": "Enables workforce planning",
    "Tier 8": "Enables event-driven forecasting",
    "Tier 9": "Enables omnichannel optimization",
    "Tier 10": "Enables forecast accuracy tracking",
}

for tier in tier_order:
    tier_df = df[df["Priority Tier"] == tier]
    categories = tier_df["Category"].unique()
    for cat in categories:
        cat_count = len(tier_df[tier_df["Category"] == cat])
        summary_data["Priority Tier"].append(tier)
        summary_data["Category"].append(cat)
        summary_data["Number of Fields"].append(cat_count)
        summary_data["Impact Description"].append(tier_impacts.get(tier, ""))

summary_df = pd.DataFrame(summary_data)

with pd.ExcelWriter("data_request_fields.xlsx", engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="All Fields", index=False)
    summary_df.to_excel(writer, sheet_name="Summary by Tier", index=False)

    workbook = writer.book

    all_fields_sheet = writer.sheets["All Fields"]
    all_fields_sheet.column_dimensions["A"].width = 25
    all_fields_sheet.column_dimensions["B"].width = 12
    all_fields_sheet.column_dimensions["C"].width = 35
    all_fields_sheet.column_dimensions["D"].width = 12
    all_fields_sheet.column_dimensions["E"].width = 40
    all_fields_sheet.column_dimensions["F"].width = 40

    summary_sheet = writer.sheets["Summary by Tier"]
    summary_sheet.column_dimensions["A"].width = 15
    summary_sheet.column_dimensions["B"].width = 25
    summary_sheet.column_dimensions["C"].width = 18
    summary_sheet.column_dimensions["D"].width = 45

print("Excel file created: data_request_fields.xlsx")
print(f"Total fields: {len(df)}")
