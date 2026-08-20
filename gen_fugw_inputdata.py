
import os
import pandas as pd
from tqdm import tqdm


index_dir = 'data/trait_nt/'
index_files = os.listdir(index_dir)
print(index_files)
output_dir = 'fugw/informa_gwascatalog/input/'

# trait_dic
for index_file in tqdm(index_files):
    nt_name = index_file.split('_index.csv')[0]
    print(nt_name)
    target_index = pd.read_csv(index_dir + index_file, header=None)
    target_index = target_index[0].tolist()
    traits = pd.read_csv('data/trait_dic.tsv', sep='\t', header=None)
    traits = traits[traits[0].isin(target_index)]
    print(traits.shape)

    traits.to_csv(output_dir + nt_name + '_trait_dic.tsv', header=None, sep='\t', index=False)



data_dir = 'embeddings/'

data_dist = [
    {'model':'umlsbert', 'file':'cossim_embedding_umlsbert.csv'},
    {'model':'modernbert', 'file':'cossim_embedding_modernbert.csv'},
    {'model':'BCmodernbertST', 'file':'cossim_embedding_BCmodernbertST.csv'},
    {'model':'modernbertST1', 'file':'cossim_embedding_modernbertST1.csv'},
    {'model':'modernbertST2', 'file':'cossim_embedding_modernbertST2.csv'},
    {'model':'bgem3dense', 'file':'densescore.csv'},
    {'model':'colbert', 'file':'colbertscore.csv'},
    {'model':'openai', 'file':'OpenAI/trait_similarity_20251215.pkl'},
    {'model':'clinicalbert', 'file':'20260210/cossim_embedding_05.csv'},
    {'model':'clinicalmodernbert', 'file':'20260210/cossim_embedding_06.csv'},
]

data_emb = [
    {'model':'openai', 'file':'OpenAI/trait_embeddings_20251215_emb.pkl'},
    {'model':'bgem3dense', 'file':'embedding_bgem3dense.csv'},
    {'model':'umlsbert', 'file':'embedding_umlsbert.csv'},
    {'model':'modernbert', 'file':'embedding_modernbert.csv'},
    {'model':'BCmodernbertST', 'file':'embedding_BCmodernbertST.csv'},
    {'model':'modernbertST1', 'file':'embedding_modernbertST1.csv'},
    {'model':'modernbertST2', 'file':'embedding_modernbertST2.csv'},
    {'model':'clinicalbert', 'file':'20260210/embedding_05.csv'},
    {'model':'clinicalmodernbert', 'file':'20260210/embedding_06.csv'},
]


# read files for features
print("generate features")
for index_file in tqdm(index_files):
    nt_name = index_file.split('_index.csv')[0]
    print(nt_name)
    target_index = pd.read_csv(index_dir + index_file, header=None)
    target_index = target_index[0].tolist()
    #print(target_index)

    for data_file in data_emb:
        model_name = data_file['model']
        print(model_name)
        if '.pkl' in data_file['file']:
            df = pd.read_pickle(data_dir + data_file['file'])
        else:
            if '.tsv' in data_file['file']:
                sep = '\t'
            else:
                sep=','
            df = pd.read_csv(data_dir + data_file['file'], sep=sep, header=None)
        print(df.shape)
        subset_df = df.loc[df.index.isin(target_index)]
        print(subset_df.shape)
        subset_df.to_csv(output_dir + 'feat/' + nt_name + '_'  + model_name + '_features.csv', header=None, index=False)


print("Calucurate distance matrix only for GWAScatalog and Informa")
#index_files = [i for i in index_files if i in ['GWAScatalog_index.csv', 'Informa_index.csv']]
index_files = [i for i in index_files if i in ['Informa_index.csv']]
print(index_files)

# read files for distance matrices
print("generate distance matrices")
for index_file in tqdm(index_files):
    nt_name = index_file.split('_index.csv')[0]
    print(nt_name)
    target_index = pd.read_csv(index_dir + index_file, header=None)
    target_index = target_index[0].tolist()
    #print(target_index)
        
    for data_file in data_dist:
        model_name = data_file['model']
        print(model_name)
        if '.pkl' in data_file['file']:
            df = pd.read_pickle(data_dir + data_file['file'])
        else:
            if '.tsv' in data_file['file']:
                sep = '\t'
            else:
                sep=','
            df = pd.read_csv(data_dir + data_file['file'], sep=sep, header=None)
        print(df.shape)
        subset_df = df.loc[df.index.isin(target_index)]
        print(subset_df.shape)
        subset_df = subset_df.iloc[:, target_index]
        print(subset_df.shape)
        subset_df.to_csv(output_dir + 'dist/' + nt_name + '_'  + model_name + '_dist.csv', header=None, index=False)




        

