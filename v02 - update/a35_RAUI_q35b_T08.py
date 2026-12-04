# Codes for RAUI (Uncertainty Indicators Built With Artificial Intelligence)
# By Samuel Hurtado and Morteza Ghomi
# https://www.bde.es/wbe/en/publicaciones/analisis-economico-investigacion/documentos-trabajo/raui-uncertainty-indicators-built-with-artificial-intelligence.html

import os
import re
import gc
import ollama
import sys

import numpy as np
import pandas as pd

from tqdm import tqdm
from pathlib import Path

# stuff that's unique to this script in particular

MY_TOPIC = 8 # goes from 1 to 10

MY_COUNTRY = sys.argv[1].upper() # set when calling this script, e.g. python myscript.py PT

MY_LONG_PROMPT = (
    "You are a helpful assistant that provides numeric values to capture the level of sentiment and uncertainty in newspaper articles. \n"
    "I will provide a news article that talks about fiscal policy and debt sustainability. \n"
    "Give me a numerical assessment of sentiment (0 if it is very negative, 5 if it is neutral, 10 if it is very positive) "
    "and uncertainty (0 if there is little uncertainty, 10 if there is a lot of uncertainty) "
    "that reflects the way this news article talks about \n"
    "fiscal policy, sustainability of the public debt, taxes, tax incentives, pensions, public expenditure, fiscal rules, risk premium of public debt, government budgets, etc."
    "(if the news does not talk about any of these topics, simply respond None, None). \n"
    "Give me a simple answer. If the evaluation is that the sentiment value is Vs and the uncertainty value is Vu, "
    "give the answer in the following format: \n"
    "Sentiment Vs, Uncertainty Vu. \n"
    "These are some examples of hypothetical news headlines and what their assessment might be: \n"
    "Opposition warns: the increase in military spending will be followed by hidden tax increases (Sentiment 4, Uncertainty 6). \n"
    "Opposition claims council debt has increased 211% and warns of higher taxes (Sentiment 2, Uncertainty 7). \n"
    "Local council approves a budget of 130 million with no tax increases that prioritizes social spending, education and the local economy (Sentiment 8, Uncertainty 2). \n"
    "Opposition demands tax reductions for agriculture in response to the uncertainty over USA tariffs (Sentiment 5, Uncertainty 7). \n"
    "Trump threatens Harvard with removing its tax-exempt status after freezing 2.2 billion for not yielding to his political demands (Sentiment 3, Uncertainty 8). \n"
    "Government does not rule out further tax cuts: we may have some room for maneuver (Sentiment 7, Uncertainty 6). \n"
    "Portugal's Prime Minister presents a program with lower taxes and more public housing (Sentiment 8, Uncertainty 2). \n"
    "The State grants Navarre greater powers to collect newly created taxes (Sentiment 5, Uncertainty 5). \n"
    "Senate urges Government to present a budget with the abstention of Sumar, PNV and Junts, without certainty that it can be approved (Sentiment 4, Uncertainty 9). \n"
    "President reiterates his commitment to presenting a budget this year and works with parliamentary groups (Sentiment 7, Uncertainty 6). \n"
    "Thousands of people demonstrate in the three Basque capitals for decent pensions (Sentiment 6, Uncertainty 7). \n"
    "The pension reform passes first review, with warnings about sustainability (Sentiment 7, Uncertainty 8). \n"
    "Opinion: The improvement in the risk premium is here to stay (Sentiment 7, Uncertainty 5). \n"
    "The Government begins negotiations on the General State Budget (Sentiment 6, Uncertainty 5). \n"
)

# ------------------------------------------------------------------
# If output file already exists, do nothing, just exit
# ------------------------------------------------------------------

OUTPUT_FILE = f"d30_evaluations_q35B_{MY_COUNTRY}_{MY_TOPIC:02d}.parquet"

OUTPUT_FILE_PREFIX = f"d31_evaluations_q35B_{MY_COUNTRY}_{MY_TOPIC:02d}"

if Path(OUTPUT_FILE).exists():
    print(f"{OUTPUT_FILE} already exists. Nothing to do.")
    sys.exit(0)

# ------------------------------------------------------------------
# Configuration and LLM functions
# ------------------------------------------------------------------

path_news = "../data"
path_embe = "../data/qwen3_8b"

dft = pd.read_parquet("d27_topics.parquet")

MY_MODEL = 'qwen3.6:35b'
NUM_CTX = 16384


def analyze_text_with_llm(text):
    result = ollama.generate(
        model=MY_MODEL,
        system=MY_LONG_PROMPT,
        prompt=text,
        think=False,
        options={"num_ctx": NUM_CTX, "temperature": 0},
    )
    return result['response']

def extract_values(text):
    text = ' '.join(text.lower().split())

    pattern = r'.*?sentiment[\s:\-]*([\d.]+)[^\d]*uncertainty[\s:\-]*([\d.]+)'
    
    matches = re.findall(pattern, text)
    if not matches:
        return None, None

    try:
        # If multiple matches, we take the last occurrence
        return float(matches[-1][0]), float(matches[-1][1])
    except (ValueError, TypeError):
        return None, None

# ------------------------------------------------------------------
# Country mapping
# ------------------------------------------------------------------

sources_es = ["vngdia", "abc", "cindas", "eleco", "mundo", "paisn", "expnsi", "razper"]
sources_de = ["sddz", "taz", "zbild", "frarun", "berlrz", "dwelt", "tagss", "hndblt"]
sources_fr = ["lemond", "figaro", "lbrt", "lacrx"]
sources_it = ["stma", "cordes", "sole", "oggi", "larep", "fatquo"]
sources_pt = ["diarnot", "publo", "jorneon", "expreso"]
sources_uk = ["t", "ind", "dt", "grdn"]
sources_us = ["sfc", "wp", "j", "trib", "usat"]

sources = globals()[f"sources_{MY_COUNTRY.lower()}"]


# ------------------------------------------------------------------
# Cosine similarity function
# ------------------------------------------------------------------

def cosine_similarity(vector_1, vector_2):
    v1 = np.asarray(vector_1).flatten()
    v2 = np.asarray(vector_2).flatten()

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return np.dot(v1, v2) / (norm1 * norm2)


# ------------------------------------------------------------------
# Select embedding files
# ------------------------------------------------------------------

files = sorted(
    [
        filename
        for filename in os.listdir(path_embe)
        if filename.endswith(".parquet")
    ],
    reverse=False,
)

# This will contain only small monthly aggregates.
monthly_parts = []


# ------------------------------------------------------------------
# Process one file pair at a time
# ------------------------------------------------------------------

df_big = pd.DataFrame()

for file_number, filename in enumerate(files, start=1):

    print(f"Processing {file_number}/{len(files)}: {filename}")

    f_n = os.path.join(
        path_news,
        re.sub("_embeddings_qwen3_8b", "", filename),
    )

    f_e = os.path.join(path_embe, filename)

    if not os.path.exists(f_n):
        print(f"News file not found, skipping: {f_n}")
        continue

    # Read only the required columns.
    dfn = pd.read_parquet(
        f_n,
        columns=[
            "id_noticia",
            "cod_fuente",
            "fec_publicacion_dt",
            "txt_titulo",
            "txt_resumen",
            "txt_cuerpo"
        ],
    )

    # Lowercase source before filtering.
    source_lower = (
        dfn["cod_fuente"]
        .astype("string")
        .str.lower()
        .str.strip()
    )

    dfn = dfn[source_lower.isin(sources)].copy()

    if dfn.empty:
        del dfn, source_lower
        gc.collect()
        continue

    # Finish filtering and preprocessing

    dfn.drop_duplicates(subset=["id_noticia"], keep="first", inplace=True)

    t1 = dfn['txt_titulo'].fillna('').astype(str)
    t2 = dfn['txt_resumen'].fillna('').astype(str)
    t3 = dfn['txt_cuerpo'].fillna('').astype(str)
    dfn['titlebody'] = t1 + " \n " + t2 + " \n " + t3  
    
    dfn = dfn[dfn['titlebody'].str.len() >= 400]
    dfn = dfn[dfn['titlebody'].str.count(r'\d') / dfn['titlebody'].str.len() <= 0.05]
        
    dfn = dfn[['id_noticia', 'cod_fuente', 'fec_publicacion_dt', 'titlebody']]
  
    # Read embeddings.

    dfe = pd.read_parquet(
        f_e,
        columns=[
            "id_noticia",
            "embeddings",
        ],
    )
    dfe.drop_duplicates(subset=["id_noticia"], keep="first", inplace=True)

    # Merge on the unique article identifier, only for the rows that survived the selection criteria.
    df = dfn.merge(
        dfe,
        on="id_noticia",
        how="left",
    )

    # dfn and dfe are no longer required.
    del dfn, dfe, source_lower
    gc.collect()

    if df.empty:
        del df
        gc.collect()
        continue

    # Publication month.
    df["fec_publicacion_dt"] = pd.to_datetime(
        df["fec_publicacion_dt"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "fec_publicacion_dt",
            "cod_fuente",
            "embeddings",
        ]
    ).copy()

    if df.empty:
        del df
        gc.collect()
        continue

    # A monthly Period is compact and convenient for grouping.
    df["month"] = df["fec_publicacion_dt"].dt.to_period("M")

    topic_count_columns = []

    # Select the articles that belong to the current topic
    #for i, topic in dft.iterrows():
    
    i = MY_TOPIC -1 # topic number, 1 through 10
    topic = dft.iloc[i]

    topic_embedding = topic["embeddings"]
    threshold = topic['topic_threshold']

    # There is no need to retain the cosine values after classification.
    # Create the 0/1 membership column directly.
    df['cs'] = (
        df["embeddings"].apply(
            lambda article_embedding: cosine_similarity(
                article_embedding,
                topic_embedding,
            )
        )
        >= threshold
    ).astype("uint8")
    
    df = df[df['cs'] == 1]
    
    # --- FIX: Check if any rows match the topic criteria ---
    if df.empty:
        del df
        gc.collect()
        continue
    # -------------------------------------------------------

    # Process each selected article with the LLM
    
    tqdm.pandas(desc="Processing articles")

    df['llm_answer'] = df['titlebody'].progress_apply(analyze_text_with_llm)

    df[['sentiment', 'uncertainty']] = list(
        df['llm_answer'].apply(extract_values)
    )
    
    df_big = pd.concat(
        [df_big, df[["id_noticia", "fec_publicacion_dt", "llm_answer", "sentiment", "uncertainty"]]],
        ignore_index=True
    )


df_big.to_parquet(OUTPUT_FILE)



df_big["sentiment"] = pd.to_numeric(df_big["sentiment"], errors="coerce")
df_big["uncertainty"] = pd.to_numeric(df_big["uncertainty"], errors="coerce")

# Build the monthly series
df_monthly = (
    df_big
    .dropna(subset=["fec_publicacion_dt"])
    .assign(month=lambda d: d["fec_publicacion_dt"].dt.to_period("M"))
    .groupby("month")
    .agg(
        m_noticias=("id_noticia", "count"),
        m_sentiment=("sentiment", "mean"),
        m_uncertainty=("uncertainty", "mean"),
    )
    .sort_index()
)

full_months = pd.period_range(
    df_monthly.index.min(), df_monthly.index.max(), freq="M"
)
df_monthly = df_monthly.reindex(full_months).fillna(0)
df_monthly["m_noticias"] = df_monthly["m_noticias"].astype(int)

# Build the monthly series
# "W" = weekly, weeks ending on Sunday by default.
# Use "W-MON" (or any weekday) if you want weeks ending on a specific day.
df_weekly = (
    df_big
    .dropna(subset=["fec_publicacion_dt"])
    .assign(week=lambda d: d["fec_publicacion_dt"].dt.to_period("W"))
    .groupby("week")
    .agg(
        w_noticias=("id_noticia", "count"),
        w_sentiment=("sentiment", "mean"),
        w_uncertainty=("uncertainty", "mean"),
    )
    .sort_index()
)

full_weeks = pd.period_range(
    df_weekly.index.min(), df_weekly.index.max(), freq="W"
)
df_weekly = df_weekly.reindex(full_weeks).fillna(0)
df_weekly["w_noticias"] = df_weekly["w_noticias"].astype(int)

# ---------- Export ----------
df_monthly.to_parquet(f"./monthly/{OUTPUT_FILE_PREFIX}_monthly.parquet", engine="pyarrow")
df_monthly.to_excel(f"./monthly/{OUTPUT_FILE_PREFIX}_monthly.xlsx", sheet_name="monthly")

df_weekly.to_parquet(f"./weekly/{OUTPUT_FILE_PREFIX}_weekly.parquet", engine="pyarrow")
df_weekly.to_excel(f"./weekly/{OUTPUT_FILE_PREFIX}_weekly.xlsx", sheet_name="weekly")

