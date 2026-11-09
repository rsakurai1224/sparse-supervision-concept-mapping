# conda activate rapids-25.08
# cd /data1/replication_king_nelson
# CUDA_VISIBLE_DEVICES=3 python embeddings/trait_similarity_colbert.py


import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM#, pipeline
import pandas as pd
import os
os.environ["HF_HOME"] = "/media/NAS/cache/huggingface"
#os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import cupy 
from FlagEmbedding import BGEM3FlagModel
BATCH_SIZE = 10
MAX_LENGTH = 2048

class Embedding:
    def __init__(self, batch_size=BATCH_SIZE, max_length=MAX_LENGTH, device=None):
        self.batch_size = batch_size
        self.max_length = max_length
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        from FlagEmbedding import BGEM3FlagModel
        self.model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True) # Setting use_fp16 to True speeds up computation with a slight performance degradation

    def get_embed(self, text, vec_type):
        if type(text) != list:
            text = text.tolist()
        
        embeddings = self.model.encode(text,
                            batch_size=self.batch_size, 
                            max_length=self.max_length,
                            return_dense=True, return_sparse=False, return_colbert_vecs=False,
                        )[vec_type]##colbert_vecs, sparse, dense_vecs

        return embeddings


    def output(self, text1, text2):
        embed1 = self.get_embed(text1, vec_type='dense_vecs')
        embed2 = self.get_embed(text2, vec_type='dense_vecs')
        
        embed_df = pd.DataFrame(embed2)
        embed_df.to_csv("embeddings/embedding_bgem3dense.csv", index=False, header=False)
        
        sim = pd.DataFrame(embed1 @ embed2.T)
        #sim = pd.DataFrame(all_pairs_cosine_similarity(embed2))        
        sim.to_csv("embeddings/densescore.csv", index=False, header=False)

        '''
        embed1 = self.get_embed(text1, vec_type='colbert_vecs')
        embed2 = self.get_embed(text2, vec_type='colbert_vecs')
        
        output_file = "embeddings/colbertscore.csv"
        if os.path.exists(output_file):
            os.remove(output_file)
        
        l=len(text1)
        for i in tqdm(range(l)):
            score_list=[]
            for j in range(l):
                score = self.model.colbert_score(embed1[i], embed2[j]).cpu().tolist()
                score_list.append(score)
            df = pd.DataFrame({'query':[text1[i]]*l,'ans':text2,'score':score_list})
            #df = pd.DataFrame({'term1':[text1[i]]*l,'term2':text2,'score':score_list})
            #df = df[df['score']>cutoff]
            df.to_csv(output_file, index=False, header=False, mode='a')
        '''
        return 0

def all_pairs_cosine_similarity(embeddings):
    normalized_embeddings = F.normalize(embeddings, p=2, dim=1)
    similarity_matrix = torch.mm(normalized_embeddings, normalized_embeddings.t())    
    return similarity_matrix

    
if __name__ == '__main__':
    trait = pd.read_csv('data/trait_dic.tsv', header=None, sep="\t")
    #trait = trait.iloc[:2]

    trait[2] = trait[1].str.lower()
    trait[3] = trait[2].str.replace('unspecified ', '') #unspecified 
    trait[4] = 'What medical term share similar pathogenesis and clinical findings with ' + trait[3].astype(str) + '?'
    #trait[4] = 'What medical term has a similar pathogenesis and clinical findings to ' + trait[3].astype(str) + '?'
    print(trait[2])

    e = Embedding()
    e.output(trait[4], trait[3])

    print('done.')
