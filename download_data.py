import os
import pandas as pd
from dotenv import load_dotenv
from mp_api.client import MPRester

load_dotenv()
api_key = os.getenv("MP_API_KEY")

fields = ["material_id", "formula_pretty", "nelements", "band_gap", "is_metal"]

with MPRester(api_key) as mpr:
    docs = mpr.materials.summary.search(is_stable=True, fields=fields)

rows = []
for doc in docs:
    rows.append({
        "material_id": str(doc.material_id),
        "formula": doc.formula_pretty,
        "nelements": doc.nelements,
        "band_gap": doc.band_gap,
        "is_metal": doc.is_metal,
    })

df = pd.DataFrame(rows)
os.makedirs("data", exist_ok = True)
df.to_csv("data/materials.csv", index = False)

print(df.shape)
print(df.head())