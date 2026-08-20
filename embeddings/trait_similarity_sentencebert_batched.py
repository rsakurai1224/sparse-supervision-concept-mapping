

# python trait_similarity_sentencebert_batched.py --model_name XX --model_id YY
# python trait_similarity_sentencebert_batched.py --model_name "joe32140/ModernBERT-base-msmarco" \
#     --model_id "modernbertST1"
# python trait_similarity_sentencebert_batched.py --model_name "nomic-ai/modernbert-embed-base" \
#     --model_id "modernbertST2"


import torch
import torch.nn.functional as F
from tqdm import tqdm
import math
from transformers import AutoTokenizer, AutoModelForMaskedLM, AutoModel#, pipeline
import pandas as pd
import os
from sentence_transformers import SentenceTransformer
import argparse

os.environ["HF_HOME"] = "/media/NAS/cache/huggingface" ## 

MODEL_NAME = "NeuML/bioclinical-modernbert-base-embeddings"
#MODEL_NAME = "joe32140/ModernBERT-base-msmarco"
#MODEL_NAME = "nomic-ai/modernbert-embed-base"

#MAX_LENGTH = 512 ## BERT の最大長（必要に応じて調整）
BATCH_SIZE = 64  ## 


def output(text, output_file, model_name):
    model = SentenceTransformer(
        model_name,
        device="cuda"
    )

    embeddings = model.encode(
        text,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
    )
    
    #embed_df = pd.DataFrame(embeddings)
    #embed_df.to_csv(output_file, index=False, header=False)
    
    scores = embeddings @ embeddings.T
    df = pd.DataFrame(scores)
    df.to_csv('cossim_' + output_file, index=False, header=False)
    return 0

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=MODEL_NAME)
    parser.add_argument("--model_id", type=str)
    args = parser.parse_args()
    
    #output_file = "embedding_BCmodernbertST.csv"
    output_file = "embedding_" + args.model_id + ".csv"
    trait = pd.read_csv('../data/trait_dic.tsv', header=None, sep="\t")

    trait[2] = trait[1].str.lower()
    trait[3] = trait[2].str.replace('unspecified ', '') #unspecified 
    #trait[4] = 'What medical term share similar pathogenesis and clinical findings with ' + trait[3].astype(str) + '?'
    #trait[4] = 'What medical term has a similar pathogenesis and clinical findings to ' + trait[3].astype(str) + '?'
    print(trait[100:103])

    output(trait[3].tolist(), output_file=output_file, model_name=args.model_name)

    print('done.')
