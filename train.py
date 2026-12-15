import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("data/features.csv")

X = df.drop(columns=["material_id", "formula", "band_gap", "is_metal"])
y = df["band_gap"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

baseline = [y_train.mean()] * len(y_test)
print("Baseline MAE:", mean_absolute_error(y_test, baseline))

model = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Random forest MAE:", mean_absolute_error(y_test, pred))