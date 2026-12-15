import os
from dotenv import load_dotenv
from mp_api.client import MPRester

load_dotenv()
api_key = os.getenv("MP_API_KEY")

with MPRester(api_key) as mpr:
    docs = mpr.materials.summary.search(
        material_ids=["mp-149"],
        fields=["material_id", "formula_pretty", "band_gap"],
    )

print(docs[0].formula_pretty, docs[0].band_gap)
