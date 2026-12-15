import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("data/materials.csv")

print(df.shape)
print(df["band_gap"].describe())
print(df["is_metal"].value_counts())
print((df["band_gap"] == 0).sum())
print(df.sort_values("band_gap", ascending=False).head(10))

plt.hist(df[df["band_gap"] > 0]["band_gap"], bins=100)
plt.xlabel("Band gap (eV)")
plt.ylabel("Number of materials")
plt.savefig("gap_histogram.png")