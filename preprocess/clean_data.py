import pandas as pd

INPUT_PATH = "data/contracts.csv"
OUTPUT_PATH = "data/clean_contracts.csv"

df = pd.read_csv(INPUT_PATH)

print("Original rows:", len(df))

df = df.dropna(subset=[
    "Award ID",
    "Recipient Name",
    "Award Amount",
    "Start Date",
    "End Date",
    "Awarding Agency",
    "Awarding Sub Agency",
    "Description"
])

df["Start Date"] = pd.to_datetime(df["Start Date"], errors="coerce")
df["End Date"] = pd.to_datetime(df["End Date"], errors="coerce")

df = df.dropna(subset=["Start Date", "End Date"])

df["duration_days"] = (df["End Date"] - df["Start Date"]).dt.days
df["start_year"] = df["Start Date"].dt.year
df["start_month"] = df["Start Date"].dt.month
df["start_quarter"] = df["Start Date"].dt.quarter

df = df[df["Award Amount"] > 0]
df = df[df["duration_days"] > 0]

df["contract_text"] = (
    "Award ID: " + df["Award ID"].astype(str) + "\n"
    + "Recipient: " + df["Recipient Name"].astype(str) + "\n"
    + "Award Amount: $" + df["Award Amount"].astype(str) + "\n"
    + "Awarding Agency: " + df["Awarding Agency"].astype(str) + "\n"
    + "Awarding Sub Agency: " + df["Awarding Sub Agency"].astype(str) + "\n"
    + "Start Date: " + df["Start Date"].astype(str) + "\n"
    + "End Date: " + df["End Date"].astype(str) + "\n"
    + "Description: " + df["Description"].astype(str)
)

df.to_csv(OUTPUT_PATH, index=False)

print("Cleaned rows:", len(df))
print("Saved:", OUTPUT_PATH)
print(df[["Recipient Name", "Award Amount", "Awarding Agency", "contract_text"]].head())