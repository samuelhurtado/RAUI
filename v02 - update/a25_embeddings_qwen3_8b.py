# Codes for RAUI (Uncertainty Indicators Built With Artificial Intelligence)
# By Samuel Hurtado and Morteza Ghomi
# https://www.bde.es/wbe/en/publicaciones/analisis-economico-investigacion/documentos-trabajo/raui-uncertainty-indicators-built-with-artificial-intelligence.html

import os
import pandas as pd
import numpy as np
import time
from tqdm import tqdm
from ollama import Client

# Functions for articles

def get_embeddings_simple(df, column_name):
    embeddings_list = []
    
    for index, text in tqdm(df[column_name].items(), total=len(df), desc="Embedding"):
        clean = str(text).strip() if pd.notnull(text) else "empty_placeholder"
            
        processed_text = " ".join(clean.split()[:MAX_WORDS])
        
        response = client.embed(model=mymodel, input=processed_text)
        embeddings_list.append(response['embeddings'][0])
            
    return embeddings_list

def get_embeddings_batched(df, column_name):
    batch_size = 10
    all_texts = df[column_name].tolist()
    embeddings_list = []
    
    for i in tqdm(range(0, len(all_texts), batch_size), desc="Processing Batches"):
        batch_raw = all_texts[i : i + batch_size]
        
        batch_processed = []
        for t in batch_raw:
            clean = str(t).strip() if pd.notnull(t) else "empty placeholder"
            if not clean:
                clean = "empty placeholder"
            batch_processed.append("passage: " + " ".join(clean.split()[:MAX_WORDS]))

        try:
            response = client.embed(model=mymodel, input=batch_processed)
            embeddings_list.extend(response['embeddings'])
            
        except Exception as e:
            # Fallback: If the batch fails, process one-by-one to find the culprit
            print(f"\nBatch starting at {i} failed ({e}). Retrying individually...")
            for text in batch_processed:
                try:
                    res = client.embed(model=mymodel, input=text)
                    embeddings_list.append(res['embeddings'][0])
                except:
                    print(f"Skipping problematic row at index {len(embeddings_list)}")
                    embeddings_list.append([0.0] * 4096) 

    return embeddings_list


##################################
##### Main program ###############
##################################

# setup and timer
start_time = time.time()
mymodel    = 'qwen3-embedding:8b'
client     = Client(host='http://localhost:11434')
MAX_WORDS = 20000

path_news = "../data"
path_embe = "../data/qwen3_8b"

# Get all files in the folder and filter for .parquet files and sort
in_files = sorted([f for f in os.listdir(path_news) if f.endswith('.parquet')], reverse=True)

# Open each file, calculate embeddings, export to parquet

for file_name in in_files:
    
    file_path_in  = os.path.join(path_news, file_name)
    file_path_out = os.path.join(path_embe, file_name.replace(".parquet", "_embeddings_qwen3_8b.parquet"))
    print(file_path_in)
    
    if os.path.exists(file_path_out):
        print("already exists --> skip")
    else:

        df = pd.read_parquet(file_path_in)
    
        t1 = df['txt_titulo'].fillna('').astype(str)
        t2 = df['txt_resumen'].fillna('').astype(str)
        t3 = df['txt_cuerpo'].fillna('').astype(str)
        df['titlebody'] = t1 + " \n " + t2 + " \n " + t3  
        
        df = df[['id_noticia', 'titlebody']]
    
        df['embeddings'] = get_embeddings_batched(df, 'titlebody')
        df['embeddings'] = df['embeddings'].apply(lambda x: np.asarray(x, dtype=np.float32))

        df = df[['id_noticia', 'embeddings']]
    
        df.to_parquet(file_path_out)
    
print('time elapsed: ' + str((time.time() - start_time)/60/60) + ' hours')


