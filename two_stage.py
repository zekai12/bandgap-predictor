import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, accuracy_score

df = pd.read_csv("data/features.csv", low_memory=False)

X = df.drop(columns=["material_id", "formula", "band_gap", "is_metal"])
y = df["band_gap"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Stage 1: metal or not
metal_train = y_train == 0
metal_test = y_test == 0
clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
clf.fit(X_train, metal_train)
metal_pred = clf.predict(X_test)
print("Metal accuracy:", accuracy_score(metal_test, metal_pred))

# Stage 2: gap, trained on non metals only
reg = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
reg.fit(X_train[~metal_train], y_train[~metal_train])
gap_pred = reg.predict(X_test)

# Combine: predicted metals get 0
final_pred = gap_pred.copy()
final_pred[metal_pred] = 0
print("Two stage MAE:", mean_absolute_error(y_test, final_pred))