"""Regenerate the sample files in samples/ (deterministic)."""
import json
import os
import random

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(7)

countries = ["CA", "US", "IN", "GB"]
cust = pd.DataFrame({
    "cust_id": range(1, 41),
    "cust_nm": [f"Customer {i:02d}" for i in range(1, 41)],
    "eml": [f"buyer{i}@example.com" for i in range(1, 41)],
    "ctry_cd": [rnd.choice(countries) for _ in range(40)],
    "Sign-up Date": [f"{rnd.randint(1, 28):02d}/{rnd.randint(1, 12):02d}/2025" for _ in range(40)],
    "zip": [f"0{rnd.randint(1000, 9999)}" for _ in range(40)],
})
cust.to_csv(os.path.join(OUT, "customers.csv"), index=False)

orders = pd.DataFrame({
    "ord_id": range(1001, 1121),
    "cust_id": [rnd.randint(1, 40) for _ in range(120)],
    "ord_dt": pd.date_range("2025-01-01", periods=120, freq="D").strftime("%Y-%m-%d"),
    "tot_amt": [f"{rnd.uniform(10, 900):.2f}" for _ in range(120)],
    "onl_flg": [rnd.choice(["Y", "N"]) for _ in range(120)],
    "stat_cd": [rnd.choice(["O", "S", "C"]) for _ in range(120)],
    "notes": [""] * 120,
    "region": ["North America"] * 120,
})
orders.loc[5, "tot_amt"] = "n/a"
orders.to_csv(os.path.join(OUT, "sls_ord_hdr.csv"), index=False)

lines = []
for o in orders["ord_id"]:
    for ln in range(1, rnd.randint(2, 4)):
        lines.append({"ord_id": o, "ln_no": ln, "prd_id": rnd.randint(1, 15), "qty": rnd.randint(1, 9),
                      "unit_prc": round(rnd.uniform(2, 120), 2)})
pd.DataFrame(lines).to_parquet(os.path.join(OUT, "order_lines.parquet"), index=False)

with pd.ExcelWriter(os.path.join(OUT, "catalog.xlsx")) as xw:
    pd.DataFrame({"prd_id": range(1, 16), "Product Name": [f"Item {i}" for i in range(1, 16)],
                  "cat_id": [rnd.randint(1, 4) for _ in range(15)],
                  "List Price": [round(rnd.uniform(5, 150), 2) for _ in range(15)]}).to_excel(xw, sheet_name="products", index=False)
    pd.DataFrame({"cat_id": [1, 2, 3, 4], "cat_nm": ["Bikes", "Parts", "Clothing", "Accessories"]}).to_excel(
        xw, sheet_name="categories", index=False)

with open(os.path.join(OUT, "sensor_readings_noheader.csv"), "w") as fh:
    for i in range(60):
        fh.write(f"{i + 1},2025-03-{(i % 28) + 1:02d} 10:{i % 60:02d}:00,{rnd.uniform(18, 30):.3f},{rnd.choice(['A', 'B'])}\n")

with open(os.path.join(OUT, "web_events.jsonl"), "w") as fh:
    for i in range(50):
        fh.write(json.dumps({"event_id": f"e{i:04d}", "ts": f"2025-04-01T12:{i % 60:02d}:00Z",
                             "user": {"id": rnd.randint(1, 40), "country": rnd.choice(countries)},
                             "page": rnd.choice(["/", "/cart", "/checkout"]), "dur_ms": rnd.randint(50, 9000)}) + "\n")
print("samples written to", OUT)
