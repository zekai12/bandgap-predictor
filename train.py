import pandas as pd
import matplotlib.pyplot as plt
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
importances = pd.Series(model.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False).head(10))

plt.scatter(y_test, pred, s=2, alpha=0.3)
plt.plot([0, 10], [0, 10], color="red")
plt.xlabel("True band gap (eV)")
plt.ylabel("Predicted band gap (eV)")
plt.savefig("parity_plot.png")