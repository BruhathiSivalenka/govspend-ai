import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
df = pd.read_csv("contracts.csv")

print("Original rows:", len(df))

df = df.dropna(subset=["Award Amount", "Start Date", "End Date"])

df["Start Date"] = pd.to_datetime(df["Start Date"])
df["End Date"] = pd.to_datetime(df["End Date"])

df["duration_days"] = (df["End Date"] - df["Start Date"]).dt.days
df["start_year"] = df["Start Date"].dt.year
df["start_month"] = df["Start Date"].dt.month
df["start_quarter"] = df["Start Date"].dt.quarter

df = df[df["duration_days"] > 0]
df = df[df["Award Amount"] > 0]

print("Cleaned rows:", len(df))

print(
    df[
        [
            "Award Amount",
            "duration_days",
            "start_year",
            "start_month",
            "start_quarter",
            "awarding_agency_id",
        ]
    ].head()
)
features = [
    "duration_days",
    "start_year",
    "start_month",
    "start_quarter",
    "awarding_agency_id"
]

X = df[features]

y = df["Award Amount"]

print("\nFeatures (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

print("\nLinear Regression model trained!")
print("Coefficients:", linear_model.coef_)
print("Intercept:", linear_model.intercept_)

predictions = linear_model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
print("\nModel Evaluation")
print("----------------")
print("R² Score:", r2)
print("MAE:", mae)
print("RMSE:", rmse)