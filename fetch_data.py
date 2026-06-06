import requests
import pandas as pd
import time

# ==========================
# USAspending API Endpoint
# ==========================
URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"

# Store every contract we collect
all_contracts = []

# Loop through 10 pages (100 records each)
for page in range(1, 11):

    payload = {
        "filters": {
            "time_period": [
                {
                    "start_date": "2020-01-01",
                    "end_date": "2026-06-01"
                }
            ],
            "award_type_codes": ["A", "B", "C", "D"]
        },

        "fields": [
            "Award ID",
            "Recipient Name",
            "Award Amount",
            "Start Date",
            "End Date",
            "Awarding Agency",
            "Awarding Sub Agency",
            "Description"
        ],

        "page": page,
        "limit": 100,
        "sort": "Award Amount",
        "order": "desc"
    }

    # Send request
    response = requests.post(URL, json=payload)

    print(f"\n========== PAGE {page} ==========")
    print("Status Code:", response.status_code)

    # Check if request failed
    if response.status_code != 200:
        print("Request failed!")
        break

    # Convert JSON into Python dictionary
    data = response.json()

    # Get list of contracts
    contracts = data.get("results", [])

    # Add contracts to master list
    all_contracts.extend(contracts)

    print("Contracts on this page:", len(contracts))
    print("Total collected:", len(all_contracts))

    # Small delay so we don't spam the API
    time.sleep(0.5)

# ==========================
# Create DataFrame
# ==========================

df = pd.DataFrame(all_contracts)

print("\n==========================")
print("FINAL DATASET")
print("==========================")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print()

print(df.head())

print("\nColumn Names:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

# ==========================
# Save CSV
# ==========================

df.to_csv("contracts.csv", index=False)

print("\n✅ contracts.csv has been saved successfully!")