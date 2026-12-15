import pandas as pd
from matminer.featurizers.conversions import StrToComposition
from matminer.featurizers.composition import ElementProperty

df = pd.read_csv("data/materials.csv")

to_comp = StrToComposition()
to_comp.set_n_jobs(1)
df = to_comp.featurize_dataframe(df, "formula")

magpie = ElementProperty.from_preset("magpie", impute_nan=True)
magpie.set_n_jobs(1)
df = magpie.featurize_dataframe(df, "composition")

df = df.drop(columns=["composition"])
print(df.shape)
df.to_csv("data/features.csv", index=False)
