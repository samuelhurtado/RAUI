# Codes for RAUI (Uncertainty Indicators Built With Artificial Intelligence)
# By Samuel Hurtado and Morteza Ghomi
# https://www.bde.es/wbe/en/publicaciones/analisis-economico-investigacion/documentos-trabajo/raui-uncertainty-indicators-built-with-artificial-intelligence.html

import os
import gc
import pandas as pd
import numpy as np
import time
from tqdm import tqdm
from ollama import Client
import pyarrow.parquet as pq

# Function for articles

def get_embeddings_simple(df, column_name):
    embeddings_list = []
    
    for index, text in tqdm(df[column_name].items(), total=len(df), desc="Embedding"):
        clean = str(text).strip() if pd.notnull(text) else "empty_placeholder"
            
        processed_text = " ".join(clean.split()[:MAX_WORDS])
        
        response = client.embed(model=mymodel, input=processed_text)
        embeddings_list.append(response['embeddings'][0])
            
    return embeddings_list
        
# Function for topics

def get_embeddings_topic(df, column_name):
    embeddings_list = []
    for index, text in tqdm(df[column_name].items(), total=len(df), desc="Embedding"):
        response = client.embed(model=mymodel, input= text)
        embeddings_list.append(response['embeddings'][0])
    return embeddings_list

# Function that computes cosine similarity

def cosine_similarity(vector_1, vector_2):
    v1 = np.asarray(vector_1).flatten()
    v2 = np.asarray(vector_2).flatten()
    
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return np.dot(v1, v2) / (norm1 * norm2)


##################################
##### Main program ###############
##################################

# setup and timer
start_time = time.time()
mymodel    = 'qwen3-embedding:8b'
client     = Client(host='http://localhost:11434')
MAX_WORDS = 20000


# calculate embeddings for topics

topic_defs  = [ 'Geopolitical tensions, armed conflicts, wars, diplomatic crises, military interventions, revolutions, coups détat, insurgencies, civil wars, territorial disputes, military escalation, ceasefires, peace negotiations, international sanctions, security threats, defense policies, geopolitical rivalries, strategic alliances, and international security. Prefer texts about military operations, armed confrontations, diplomatic disputes between countries, geopolitical instability, defense spending, military alliances such as NATO, sanctions regimes, border conflicts, revolutions, regime changes, political violence, terrorism with geopolitical implications, and international security risks. Include discussions about the geopolitical consequences of military conflicts. Ignore texts whose main topic is domestic politics without international implications, crime, judicial affairs, social protests not involving regime change or political instability, or routine diplomatic activities without significant geopolitical relevance. In summary: texts about geopolitical tensions, armed conflicts, wars, diplomatic crises, military interventions, revolutions, coups, international sanctions, security threats, defense policies, and international geopolitical risks.',
                'International trade, tariffs, trade barriers, protectionism, commercial fragmentation, globalization, deglobalization, global value chains, supply chains, reshoring, nearshoring, friendshoring, international transport of goods, logistics, customs policies, trade agreements, export restrictions, import restrictions, trade disputes, trade integration, and cross-border commerce. Ignore texts whose main topic is domestic consumption, firm-level business results, tourism, migration, or exports and imports discussed only as indicators of economic activity without reference to trade mechanisms or policies. In summary: texts about international trade, tariffs, protectionism, globalization, commercial fragmentation, global value chains, supply chains, logistics, and cross-border trade policies.',
                'Export markets, external demand, foreign demand, international demand for domestic products, exports of goods and services, export performance, export competitiveness, growth of the global economy, global economic activity, international business cycle, foreign markets, external sector, and international demand conditions. Include discussions of how economic developments abroad affect domestic production, sales, investment, or employment through external demand channels. Ignore texts whose main topic is trade policy, tariffs, protectionism, logistics, supply chains, exchange rates, or international trade disputes unless they also focus explicitly on export performance or foreign demand. In summary: texts about export markets, external demand, exports of goods and services, foreign demand conditions, export competitiveness, and the impact of global economic growth on domestic economic activity.',
                'Financial markets, stock markets, bond markets, exchange rates, interest rates, financing conditions, banks, financial institutions, credit markets, debt markets, corporate finance, public debt financing, loans, lending conditions, banking sector, financial stability, asset prices, investment funds, capital markets, monetary transmission, and financial intermediation. Include discussions of monetary policy, financial stress, credit availability, and the functioning of financial institutions. Ignore texts whose main topic is fiscal policy, public budgets, inflation, pensions, housing prices, or business investment unless the focus is explicitly on financing conditions or financial markets. In summary: texts about financial markets, stock markets, exchange rates, interest rates, banks, financial institutions, loans, debt financing, credit conditions, and financial stability.',
                'Energy prices, commodity prices, raw material prices, oil prices, crude oil, natural gas, electricity prices, fuel prices, energy markets, wholesale electricity markets, energy supply, energy shortages, commodity markets, metals prices, agricultural commodity prices, mining products, energy costs, and resource markets. Include discussions of energy supply disruptions, OPEC decisions, energy security, commodity market dynamics, and the effects of energy and commodity prices on economic activity. Ignore texts whose main topic is climate policy, environmental regulation, renewable energy deployment, energy efficiency, or inflation in general unless the focus is explicitly on energy or commodity prices. In summary: texts about energy prices, oil, natural gas, electricity, raw materials and commodity markets.',
                'Inflation, consumer prices, producer prices, price dynamics, markups, pricing behaviour, cost pass-through, core inflation, headline inflation, price pressures, inflation expectations, disinflation, deflation, retail prices, producer costs, and profit margins . Include discussions of inflation persistence, sectoral price developments, price-setting mechanisms and factors affecting price formation. Ignore texts whose main topic is energy prices, wages, taxes, monetary policy, or fiscal policy unless they also focus explicitly on their impact on inflation or pricing behaviour. In summary: texts about inflation, consumer and producer prices, markups, profit margins, price-setting behaviour, inflation expectations, and price dynamics.',
                'Wages, salaries, compensation of employees, labour costs, earnings, collective bargaining, wage agreements, labour contracts, employment conditions, employee benefits, working conditions, remuneration, payroll costs, minimum wage, wage growth, negotiated wages, labour relations, and compensation policies. Include discussions of wage negotiations, conditions in labour contracts, and non-wage compensation of employees. Ignore texts whose main topic is employment levels, unemployment, labour-force participation, skills shortages, productivity, immigration, or pensions, unless they also focus explicitly on wages or employment conditions. In summary: texts about wages, salaries, compensation of employees, collective bargaining, labour costs, employment conditions, employee benefits, and wage negotiations.',
                'Fiscal policy, government budgets, public finances, public expenditure, government spending, taxation, taxes, tax incentives, tax reforms, fiscal consolidation, fiscal stimulus, budget deficits, fiscal deficits, public debt, sustainability of public debt, sovereign debt, fiscal rules, fiscal governance, government revenues, social security finances, pensions, risk premium of public debt, and sovereign spreads. Include texts about tax measures, government spending programmes, budget preparation and execution, fiscal sustainability, debt dynamics, sovereign borrowing costs, fiscal rules, pension-system finances, public-sector balances, deficit targets, and fiscal reforms. Also include discussions of the impact of fiscal policy on economic activity, public finances, and debt sustainability. Ignore texts whose main topic is monetary policy, banking, financial markets, wages, inflation, or private debt unless they also focus explicitly on government finances or fiscal measures. In summary: texts about fiscal policy, taxes, public expenditure, public debt sustainability, government budgets, sovereign risk premia, and public finances.',
                'Housing market, residential real estate, house prices, rents, rental market, housing affordability, accessibility to housing, residential construction, housing supply, housing demand, real estate development, home ownership, residential investment, housing shortages, social housing, mortgages in terms of how they relate to housing demand, and property market conditions. Ignore texts whose main topic is financial markets, interest rates, banking, demographics, or urban planning unless they also focus explicitly on housing prices or housing-market outcomes. In summary: texts about house prices, rents, housing affordability, access to housing, residential construction, and housing supply and demand.',
                'Consumer confidence, household confidence, business confidence, economic sentiment, expectations of households, expectations of firms, confidence indicators, consumption intentions, investment intentions, domestic demand, internal demand, private consumption, household spending, business investment, economic outlook, sentiment surveys, expectations about economic conditions, and demand prospects. Include discussions of willingness of households to consume, willingness of firms to invest, retail spending, durable-goods purchases, investment plans, confidence indicators, and expectations about future economic conditions. Ignore texts whose main topic is actual GDP growth, exports, labour-market developments, inflation, financial markets, or fiscal policy, unless they also focus explicitly on confidence, expectations, consumption behaviour, investment intentions, or domestic demand. In summary: texts about household and business confidence, economic sentiment, consumption intentions, investment intentions, and internal demand dynamics.']

dft = pd.DataFrame(topic_defs, columns=['topic_def'])

dft['embeddings'] = get_embeddings_topic(dft, 'topic_def')


path_news = "../data"
path_embe = "../data/qwen3_8b"

# Get all files in the folder and filter for .parquet files and sort
in_files = sorted([f for f in os.listdir(path_news) if f.endswith('.parquet')], reverse=False)

# Open each file, get random sample, append all
# I do this weirdly because pyarrow seems to have memory leak problems

def first_n_rows(path, n, columns):
    pf = pq.ParquetFile(path)
    batch = next(pf.iter_batches(batch_size=n, columns=columns))
    return batch.to_pandas()

parts = []

sources = ["vngdia", "abc", "cindas", "eleco", "mundo", "paisn", "expnsi", "razper"]

for file_name in in_files:
    
    file_path_txt  = os.path.join(path_news, file_name)
    file_path_emb = os.path.join(path_embe, file_name.replace(".parquet", "_embeddings_qwen3_8b.parquet"))
    print(file_path_txt)
    
    if os.path.exists(file_path_emb):
        
        dfn = first_n_rows(file_path_txt, 1000, ['id_noticia', "cod_fuente", "txt_titulo", "txt_resumen", "txt_cuerpo"])
        dfe = first_n_rows(file_path_emb, 1000, ['id_noticia', 'embeddings'])

        source_lower = (
            dfn["cod_fuente"]
            .astype("string")
            .str.lower()
            .str.strip()
        )
    
        dfn = dfn[source_lower.isin(sources)].copy()
    
        if dfn.empty:
            del dfn, dfe, source_lower
            gc.collect()
            continue

        parts.append(dfn.merge(dfe, on='id_noticia', how='inner'))
        
        del dfn, dfe
        gc.collect()

df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()




# calculate cosine similarities

for i, topic in dft.iterrows():
    mycol = f'cs_{i+1}'
    mytopicemb = topic['embeddings']
    df[mycol] = df['embeddings'].apply(lambda x: cosine_similarity(x, mytopicemb))

# export results

df = df.drop(columns=['embeddings'])

df.to_parquet("d26_test_qwen3_80.parquet")
df.to_excel("d26_test_qwen3_80.xlsx", index=False)

print('time elapsed: ' + str((time.time() - start_time)/60/60) + ' hours')


