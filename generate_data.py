"""Generate a synthetic e-commerce browsing dataset (6,000 sessions) for purchase prediction.

All data is synthetic and for learning only. It includes realistic data-quality problems
(missing values, extreme outliers and duplicate rows) so the notebook can show pre-processing.
Run:  python generate_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 6000

age = np.clip(rng.normal(34, 10, N).round(), 18, 65)
gender = rng.choice(["Male", "Female"], N, p=[0.48, 0.52])
device = rng.choice(["Mobile", "Desktop", "Tablet"], N, p=[0.58, 0.34, 0.08])
source = rng.choice(["Organic Search", "Paid Ads", "Social Media", "Email", "Direct"], N, p=[0.30, 0.25, 0.20, 0.10, 0.15])
visitor = rng.choice(["New", "Returning"], N, p=[0.62, 0.38])

pages = np.clip(rng.poisson(5, N) + 1, 1, 40)
time_min = np.clip(rng.gamma(2.2, 1.6, N) + pages * 0.35, 0.3, None).round(1)
products = np.clip(rng.binomial(pages, 0.55), 0, None)
p_cart = np.clip(0.05 + 0.06 * products, 0, 0.7)
items = np.where(rng.random(N) < p_cart, rng.integers(1, 6, N), 0)
cart_value = np.where(items > 0, (items * rng.lognormal(6.4, 0.6, N)).round(0), 0)
discount = rng.choice([0, 1], N, p=[0.7, 0.3])
prev = np.where(visitor == "Returning", np.clip(rng.poisson(1.6, N), 0, 8), 0)

src_eff = {"Email": 0.6, "Direct": 0.3, "Organic Search": 0.1, "Paid Ads": 0.0, "Social Media": -0.3}
dev_eff = {"Desktop": 0.25, "Tablet": 0.0, "Mobile": -0.15}
logit = (-5.4 + 0.10 * pages + 0.045 * time_min + 0.05 * products
         + 1.3 * (items > 0) + 0.0003 * np.minimum(cart_value, 5000)
         + 0.7 * discount + 0.45 * np.minimum(prev, 5) + 0.5 * (visitor == "Returning")
         + np.vectorize(src_eff.get)(source) + np.vectorize(dev_eff.get)(device)
         - 0.01 * (age - 35) + rng.normal(0, 0.8, N))
purchased = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "session_id": [f"S{100001 + i}" for i in range(N)], "age": age, "gender": gender, "device": device,
    "traffic_source": source, "visitor_type": visitor, "pages_viewed": pages, "time_on_site_min": time_min,
    "products_viewed": products, "items_in_cart": items, "cart_value": cart_value,
    "discount_offered": discount, "previous_purchases": prev, "purchased": purchased})

# --- add realistic data-quality problems ---
for col, frac in [("age", 0.03), ("time_on_site_min", 0.02), ("cart_value", 0.015)]:
    df.loc[rng.choice(N, int(N * frac), replace=False), col] = np.nan
df.loc[rng.choice(N, 30, replace=False), "time_on_site_min"] *= 12          # extreme outliers
df = pd.concat([df, df.sample(40, random_state=1)], ignore_index=True)     # duplicate rows
df.to_csv("ecommerce_purchase_data.csv", index=False)
print(df.shape, "purchase rate:", round(df.purchased.mean(), 3))
