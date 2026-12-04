# Codes for RAUI (Uncertainty Indicators Built With Artificial Intelligence)
# By Samuel Hurtado and Morteza Ghomi
# https://www.bde.es/wbe/en/publicaciones/analisis-economico-investigacion/documentos-trabajo/raui-uncertainty-indicators-built-with-artificial-intelligence.html

import sys
import pandas as pd


MY_COUNTRY = sys.argv[1].upper() # set when calling this script, e.g. python myscript.py PT

# 1. Load the 10 dataframes
for i in range(1, 11):
    path = f"./monthly/d31_evaluations_q35B_{MY_COUNTRY}_{i:02d}_monthly.parquet"
    globals()[f"df{i}"] = pd.read_parquet(path)

# 2. Rename columns with the _N subscript suffix
renamed = [
    globals()[f"df{i}"].rename(columns={
        "m_noticias":    f"number_{i}",
        "m_sentiment":   f"sentiment_{i}",
        "m_uncertainty": f"uncertainty_{i}",
    })
    for i in range(1, 11)
]

# 3. Outer-merge on the week index (keeps ALL weeks from ALL dataframes)
df_monthly = renamed[0]
for df in renamed[1:]:
    df_monthly = df_monthly.join(df, how="outer")

del df1, df2, df3, df4, df5, df6, df7, df8, df9, df10

# 4. Clean up: sort by week, fill missing weeks with 0, cast counts to int
df_monthly = df_monthly.sort_index()

noticias_cols = [c for c in df_monthly.columns if c.startswith("number_")]
df_monthly[noticias_cols] = df_monthly[noticias_cols].fillna(0).astype(int)

# 5. Preprocess amplifiers (share of news that belong to each topic, each week)

CUTOFF = pd.Timestamp("2024-12-31")
mask = df_monthly.index.to_timestamp(how="end") <= CUTOFF

number_cols = [f"number_{i}" for i in range(1, 11)]

number_total = df_monthly.loc[mask, number_cols].to_numpy().sum()
number_total_i = {
    i: df_monthly.loc[mask, f"number_{i}"].sum()
    for i in range(1, 11)
}

for i in range(1, 11):
    scaler = 0.1 * number_total / number_total_i[i]
    df_monthly[f"number_{i}"] = df_monthly[f"number_{i}"] * scaler

total = df_monthly[number_cols].sum(axis=1)
for i in range(1, 11):
    df_monthly[f"amp_{i}"] = df_monthly[f"number_{i}"].div(total).fillna(0)
    
# 6. Preprocess signals (substract mean and divide by standard deviation)

ind_cols = [f"sentiment_{i}" for i in range(1, 11)] + \
           [f"uncertainty_{i}" for i in range(1, 11)]

for col in ind_cols:
    mu = df_monthly.loc[mask, col].mean()
    sd = df_monthly.loc[mask, col].std()
    df_monthly[col] = (df_monthly[col] - mu) / sd
    
# 7. Compute aggregate RASI and RAUI, contributions, and per-topic RASI and RAUI

# 7.1. preliminary
for i in range(1, 11):
    df_monthly[f"RASI_{i}"] = df_monthly[f"sentiment_{i}"] * df_monthly[f"amp_{i}"]
    df_monthly[f"RAUI_{i}"] = df_monthly[f"uncertainty_{i}"] * df_monthly[f"amp_{i}"]
    
RASI_cols = [f"RASI_{i}" for i in range(1, 11)]
RAUI_cols = [f"RAUI_{i}" for i in range(1, 11)]

df_monthly["RASI"] = df_monthly[RASI_cols].sum(axis=1)
df_monthly["RAUI"] = df_monthly[RAUI_cols].sum(axis=1)

# 7.2. contributions and aggregate indicators

sd_RASI = df_monthly.loc[mask, "RASI"].std()
sd_RAUI = df_monthly.loc[mask, "RAUI"].std()

for i in range(1, 11):
    df_monthly[f"RASI_contr_{i}"] = df_monthly[f"RASI_{i}"] / sd_RASI
    df_monthly[f"RAUI_contr_{i}"] = df_monthly[f"RAUI_{i}"] / sd_RAUI

df_monthly["RASI"] = df_monthly["RASI"] / sd_RASI
df_monthly["RAUI"] = df_monthly["RAUI"] / sd_RAUI

# 7.3. per-topic indicators

ind_cols = [f"RASI_{i}" for i in range(1, 11)] + \
           [f"RAUI_{i}" for i in range(1, 11)]

for col in ind_cols:
    sd = df_monthly.loc[mask, col].std()
    df_monthly[col] = df_monthly[col] / sd
    
# 8. export

df_monthly.to_parquet(f"RASI_RAUI_{MY_COUNTRY}_monthly.parquet", engine="pyarrow")

keep_cols = (
    ["RASI", "RAUI"]
    + [f"RASI_{i}" for i in range(1, 11)]
    + [f"RAUI_{i}" for i in range(1, 11)]
    + [f"RASI_contr_{i}" for i in range(1, 11)]
    + [f"RAUI_contr_{i}" for i in range(1, 11)]
)

df_monthly = df_monthly[keep_cols]

df_monthly.to_excel(f"RASI_RAUI_{MY_COUNTRY}_monthly.xlsx")
