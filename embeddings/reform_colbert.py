

import pandas as pd
from tqdm import tqdm

trait = pd.read_csv('../data/trait_dic.tsv', header=None, sep='\t')
trait_num = len(trait)
filename = "colbertscore.csv.bak"
chunk_size =trait_num# 10000 # Define the number of rows per chunk
flg=True

# pd.read_csv with chunksize returns an iterator
for chunk in tqdm(pd.read_csv(filename, chunksize=chunk_size, header=None)):
    df = pd.DataFrame(chunk.iloc[:,2])
    df = df.reset_index(level=None, drop=True, inplace=False)
    if flg:
        df.T.to_csv('colbertscore.csv', header=False, index=False, mode='w')
        flg=False
    else:
        df.T.to_csv('colbertscore.csv', header=False, index=False, mode='a')

