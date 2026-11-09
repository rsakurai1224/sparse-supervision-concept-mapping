

# CUDA_VISIBLE_DEVICES=3 python embeddings/trait_similarity_umlsbert.py


import torch
import torch.nn.functional as F
from tqdm import tqdm
import math
from transformers import AutoTokenizer, AutoModelForMaskedLM, AutoModel#, pipeline
import pandas as pd
import os

os.environ["HF_HOME"] = "/media/NAS/cache/huggingface" ## 

#MODEL_NAME = "GanjinZero/UMLSBert_ENG" 
MODEL_NAME = "thomas-sounack/BioClinical-ModernBERT-base"
MAX_LENGTH = 8192 ## BERT の最大長（必要に応じて調整）
BATCH_SIZE = 64  ## 


class Embedding:
    def __init__(
            self, 
            model_name: str = MODEL_NAME, 
            max_length: int = MAX_LENGTH, 
            batch_size: int = BATCH_SIZE, 
            device=None
        ):
        self.batch_size = batch_size
        self.max_length = max_length

        if device is None:
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name) 
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def _compute_batch_embeddings(
        self,
        texts,
    ):
        """texts: list[str] （バッチ分）
        戻り値: (batch_size, hidden_size) の文章埋め込み
        """
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

        # hidden_states: tuple of (layer0, layer1, ..., layer_last)
        hidden_states = outputs.hidden_states
        last_4_layers = hidden_states[-4:]                       # 4 x (B, L, H)
        last_4_layers_stack = torch.stack(last_4_layers, dim=0)  # (4, B, L, H)
        token_embeddings = last_4_layers_stack.mean(dim=0)       # (B, L, H)

        # mean pooling（padding を除外）
        mask = attention_mask.unsqueeze(-1)                        # (B, L, 1)
        mask = mask.expand(token_embeddings.size())                # (B, L, H)
        masked_embeddings = token_embeddings * mask                # padding部 0
        sum_embeddings = masked_embeddings.sum(dim=1)              # (B, H)
        token_counts = attention_mask.sum(dim=1).unsqueeze(-1)     # (B, 1)
        sentence_embeddings = sum_embeddings / token_counts        # (B, H)

        return sentence_embeddings  # (batch_size, hidden_size)


    def _get_sentence_embeddings_batched(
        self,
        texts,
    ):
        """大量の texts をバッチに分けて順次埋め込みを計算する。

        texts: list[str]
        戻り値: torch.Tensor, shape = (len(texts), hidden_size)
        """

        all_embeddings = []
        n = len(texts)
        num_batches = math.ceil(n / self.batch_size)

        for i in tqdm(range(num_batches)):
            start = i * self.batch_size
            end = min((i + 1) * self.batch_size, n)
            batch_texts = texts[start:end]

            batch_embs = self._compute_batch_embeddings(
                batch_texts,
            )
            all_embeddings.append(batch_embs.cpu())  # CPUに戻してメモリ節約

            # 大量データを回すときの保険
            if self.device == "cuda":
                torch.cuda.empty_cache()

            #print(f"Processed batch {i+1}/{num_batches} (size={len(batch_texts)})")

        # (N, H) に連結
        sentence_embeddings = torch.cat(all_embeddings, dim=0)
        return sentence_embeddings

    def output(self, text, output_file, ):
        embed = self._get_sentence_embeddings_batched(text.tolist())
                
        embed_df = pd.DataFrame(embed.detach().cpu().numpy())
        embed_df.to_csv(output_file, index=False, header=False)

        scores = all_pairs_cosine_similarity(embed)
        df = pd.DataFrame(scores)
        df.to_csv('cossim_' + output_file, index=False, header=False)
        return 0

def all_pairs_cosine_similarity(embeddings):
    normalized_embeddings = F.normalize(embeddings, p=2, dim=1)
    similarity_matrix = torch.mm(normalized_embeddings, normalized_embeddings.t())    
    return similarity_matrix

if __name__ == '__main__':
    #output_file = "embedding_umlsbert.csv"
    output_file = "embedding_modernbert.csv"
    trait = pd.read_csv('../data/trait_dic.tsv', header=None, sep="\t")

    trait[2] = trait[1].str.lower()
    trait[3] = trait[2].str.replace('unspecified ', '') #unspecified 
    #trait[4] = 'What medical term share similar pathogenesis and clinical findings with ' + trait[3].astype(str) + '?'
    #trait[4] = 'What medical term has a similar pathogenesis and clinical findings to ' + trait[3].astype(str) + '?'
    print(trait[100:103])

    e = Embedding()
    e.output(trait[3], output_file=output_file)

    print('done.')
