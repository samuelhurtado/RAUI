Codes for RAUI (Uncertainty Indicators Built With Artificial Intelligence)
By Samuel Hurtado and Morteza Ghomi
https://www.bde.es/wbe/en/publicaciones/analisis-economico-investigacion/documentos-trabajo/raui-uncertainty-indicators-built-with-artificial-intelligence.html

This is an updated version that uses better, bigger, more modern models:
qwen-3-embedding:8B     as the embedding model for the semantic search step
qwen-3.6-35B-A3B        as the LLM for the quantification step



a10 through a24 were the files we used to decide which models to use, they are not included here

a25_embeddings_qwen3_8b.py
runs the embedding model over the whole database

a26_embeddings_qwen3_8b_topic.py
selects a random sample of articles, calculates cosine similarity against the embedding of each topic, and outputs an xls file
use this to select where you put the threshold for each topic

a27_embeddings_qwen3_8b_topic_save.py
saves the embeddings of the topics and their thresholds

a35_RAUI_q35b_T01.py
gets the LLM responses for the selected news articles for one topic

a36_RAUI_monthly.py
processes the results at monthly frequency

a36_RAUI_weekly.py
processes the results at weekly frequency
