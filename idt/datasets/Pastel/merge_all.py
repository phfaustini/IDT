from glob import glob

import pandas as pd


if __name__ == "__main__":
    out_dict = {"sentence":[], "split":[],
                "country":[], "age":[], "education":[], "gender":[], "ethnic":[], "politics":[]}
    tsvs = sorted(glob("*tsv"))
    dfs_train = []
    dfs_dev = []
    dfs_test = []
    for tsv in tsvs:
        label = tsv.split("_")[-1].replace(".tsv", "")
        split = tsv.split("_")[0]
        df = pd.read_csv(tsv, sep='\t', on_bad_lines='skip', header=None, names=['line', label, 'sentence'])
        del df['line']
        df['sentence'] = df.apply(lambda x: x['sentence'].lower(), axis=1)
        df['split'] = split
        df.drop_duplicates(subset=['sentence'], inplace=True, keep='first')
        if split == 'dev':
            dfs_dev.append(df)
        elif split == 'train':
            dfs_train.append(df)
        else:
            dfs_test.append(df)


df_test = dfs_test[0]
for i in range(1, len(dfs_test)):
    df_test = df_test.merge(dfs_test[i], left_on='sentence', right_on='sentence', suffixes=["", i])
    del df_test[f'split{i}']
    df_test.reset_index(drop=True, inplace=True)
df_dev = dfs_dev[0]
for i in range(1, len(dfs_dev)):
    df_dev = df_dev.merge(dfs_dev[i], left_on='sentence', right_on='sentence', suffixes=["", i])
    del df_dev[f'split{i}']
    df_dev.reset_index(drop=True, inplace=True)
df_train = dfs_train[0]
for i in range(1, len(dfs_train)):
    df_train = df_train.merge(dfs_train[i], left_on='sentence', right_on='sentence', suffixes=["", i])
    del df_train[f'split{i}']
    df_train.reset_index(drop=True, inplace=True)
df_full = pd.concat((df_train, df_dev, df_test))
df_train.to_csv("processed/train.csv", index=False)
df_dev.to_csv("processed/dev.csv", index=False)
df_test.to_csv("processed/test.csv", index=False)
df_full.to_csv("processed/full.csv", index=False)

