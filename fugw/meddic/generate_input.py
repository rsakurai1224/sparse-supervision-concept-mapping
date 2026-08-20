import pandas as pd
import numpy as np
import argparse
from pathlib import Path


RANDOM_SEED = 52
INPUT_PATH = "./input/"
#OUTPUT_PATH = "./output/"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--random_seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    df = pd.read_parquet("embeddings_20260608.parquet")
    df = df[df['vec_用語_openai'].isnull()==False]
    df_shuffled = df.sample(frac=1, random_state=args.random_seed)
    index = df_shuffled.index
    df_split = np.array_split(df_shuffled, 10)
    #len(df_split)

    df0 = df_split[0]
    for j in [2,4,6,8]:
        df0 = pd.concat([df0, df_split[j]]) 
    #print(df0.shape)

    #path = "input/"
    path = Path(INPUT_PATH)
    path.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        pd.DataFrame(df0.index).to_csv(INPUT_PATH + "index1_pattern" + str(i) + ".csv", index=False, header=False)
        feature1 = np.array(df0['vec_用語_openai'].tolist())
        pd.DataFrame(feature1).to_csv(INPUT_PATH + "feat1_pattern" + str(i) + ".csv", index=False, header=False)
        dist1 = (feature1 @ feature1.T)
        pd.DataFrame(dist1).to_csv(INPUT_PATH + "dist1_pattern" + str(i) + ".csv", index=False, header=False)

    df0_list = []
    index_list = [[2,4,6,8],[2,4,6,7],[2,4,5,7],[2,3,5,7],[1,3,5,7]]
    for k in range(len(index_list)):
        df0 = df_split[0]
        for j in index_list[k]:
            df0 = pd.concat([df0, df_split[j]]) 
        print(df0.shape)
        df0_list.append(df0)

    for i in range(len(df0_list)):
        df0 = df0_list[i]
        pd.DataFrame(df0.index).to_csv(INPUT_PATH + "index2_pattern" + str(i) + ".csv", index=False, header=False)
        feature2 = np.array(df0['vec_説明_openai'].tolist())
        pd.DataFrame(feature2).to_csv(INPUT_PATH + "feat2_pattern" + str(i) + ".csv", index=False, header=False)
        dist2 = (feature2 @ feature2.T)
        pd.DataFrame(dist1).to_csv(INPUT_PATH + "dist2_pattern" + str(i) + ".csv", index=False, header=False)
    
    print("Done!")
    return 0

if __name__=="__main__":
    main()
