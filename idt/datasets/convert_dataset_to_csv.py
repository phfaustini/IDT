import argparse
import os
import ast
import zipfile
from glob import glob
from pprint import pprint
from typing import Tuple

import langid
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import load_dataset


def get_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="shakespeare")
    parser.add_argument("--project_folder", type=str, default="/scratch/yp42/PrivacyAttack/privacy_attack")
    return parser


def load_app_reviews(project_folder: str) -> Tuple[str]:
    dst = load_dataset("app_reviews")['train'].to_pandas()
    MIN_CHAR_LENGTH = 25
    TOPICS = {'com.google.android.apps.authenticator2':0, 'net.sourceforge.opencamera':1}
    dst = dst[(dst['review'].str.len() > MIN_CHAR_LENGTH) & (dst['package_name'].isin(TOPICS.keys()))]
    dst = dst[['review', 'package_name', 'star']]
    dst = dst[dst['star']!=3]  # Only keep good/bad reviews
    dst['review'] = dst.apply(lambda x: x['review'].lower(), axis=1)
    dst['sentiment'] = dst.apply(lambda x: 0 if x['star'] < 3 else 1, axis=1)  # Bad: 0, Pos: 1
    dst['topic'] = dst.apply(lambda x: TOPICS[x['package_name']], axis=1)
    os.makedirs(os.path.join(project_folder, "datasets/app_reviews"), exist_ok=True)
    attacker_train_path = os.path.join(project_folder, "datasets/app_reviews", "attacker_train.csv")
    attacker_eval_path = os.path.join(project_folder, "datasets/app_reviews", "attacker_eval.csv")
    target_test_path = os.path.join(project_folder, "datasets/app_reviews", "target_test.csv")
    target_eval_path = os.path.join(project_folder, "datasets/app_reviews", "target_eval.csv")
    target_train_path = os.path.join(project_folder, "datasets/app_reviews", "target_train.csv")

    # 4,060 reviews remaining -> 2,030 each
    target_data, attacker_data = train_test_split(dst, test_size=.5, random_state=42)
    attacker_data_train, attacker_data_eval = train_test_split(attacker_data, test_size=530, random_state=42)
    target_data_train, target_data_eval = train_test_split(target_data, test_size=230, random_state=42)
    target_data_train, target_data_test = train_test_split(target_data_train, test_size=300, random_state=42)

    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    target_data_test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


def load_shakespeare(project_folder: str) -> Tuple[str]:
    pairs_sentences_path = os.path.join(project_folder, "datasets/shakespeare/align", "pairs_sentences.csv")
    all_sentences_path = os.path.join(project_folder, "datasets/shakespeare/align", "all_sentences.csv")
    if os.path.exists(pairs_sentences_path) and os.path.exists(all_sentences_path):
        print("Dataset already processed!")
        return pairs_sentences_path, all_sentences_path

    def _load_pairs(folder: str) -> pd.DataFrame:
        files = sorted(glob(folder + "/*_modern.snt.aligned"))
        data_org, data_mod = [], []
        for modern_path in files:
            play = modern_path.split("/")[-1].split("_")[0]
            play_set = modern_path.split("/")[-3]
            original_path = modern_path.replace("modern", "original")
            with open(original_path, 'r', encoding='utf8') as f:
                lines = f.readlines()
                data_org.extend(((i.rstrip(), 0, play, play_set) for i in lines))
            with open(modern_path, 'r', encoding='utf8') as f:
                lines = f.readlines()
                data_mod.extend(((i.rstrip(), 1, play, play_set) for i in lines))
        X_org, y_org, play_org, play_set = zip(*data_org)
        X_mod, y_mod, play_mod, play_set = zip(*data_mod)
        df_dict = {"original_sentence":X_org, "modern_sentence": X_mod, "play_set": play_set, "play": play_org}
        df = pd.DataFrame.from_dict(df_dict)
        df["play"] = df.apply(lambda x: x['play'] if x['play'] != "julius-caesar" else "juliuscaesar", axis=1)
        df["play"] = df.apply(lambda x: x['play'] if x['play'] != "romeo-and-juliet" else "romeojuliet", axis=1)
        df["play"] = df.apply(lambda x: x['play'] if x['play'] != "merchant" else "merchant-of-venice", axis=1)
        df["play"] = df.apply(lambda x: x['play'] if x['play'] != "msnd" else "midsummer-nights-dream", axis=1)
        return df
    if not os.path.exists(os.path.join(project_folder, "datasets/shakespeare")):
        with zipfile.ZipFile(os.path.join(project_folder, "datasets/shakespeare.zip"), 'r') as zip_ref:
            zip_ref.extractall(os.path.join(project_folder, "datasets"))
    if not os.path.exists(pairs_sentences_path):
        plays_folder = os.path.join(project_folder, "datasets/shakespeare/align/plays/merged")
        plays2_folder = os.path.join(project_folder, "datasets/shakespeare/align/plays2/merged")
        df_plays = _load_pairs(plays_folder)
        df_plays2 = _load_pairs(plays2_folder)
        df = pd.concat((df_plays, df_plays2))
        df.to_csv(pairs_sentences_path, index=False)
    else:
        df = pd.read_csv(pairs_sentences_path)
    # Keep those that source and target differ and split into train test
    df = df[df["original_sentence"] != df["modern_sentence"]].copy()
    df = df[df["original_sentence"] != df["modern_sentence"]].copy()
    df_train_pairs, df_test_pairs = train_test_split(df, test_size=2000, random_state=42)
    df_train_dict = {"sentence":pd.concat((df_train_pairs["original_sentence"] , df_train_pairs["modern_sentence"])).to_list(),
                     "play":pd.concat((df_train_pairs["play"] , df_train_pairs["play"])).to_list(),
                     "style":[0] * df_train_pairs.shape[0] + [1] * df_train_pairs.shape[0],
                     "play_set":pd.concat((df_train_pairs["play_set"] , df_train_pairs["play_set"])).to_list()}
    df_train = pd.DataFrame.from_dict(df_train_dict)
    df_test_dict = {"sentence":pd.concat((df_test_pairs["original_sentence"] , df_test_pairs["modern_sentence"])).to_list(),
                     "play":pd.concat((df_test_pairs["play"] , df_test_pairs["play"])).to_list(),
                     "style":[0] * df_test_pairs.shape[0] + [1] * df_test_pairs.shape[0],
                     "play_set":pd.concat((df_test_pairs["play_set"] , df_test_pairs["play_set"])).to_list()}
    df_test = pd.DataFrame.from_dict(df_test_dict)

    TOPICS = {k: v for v, k in enumerate(sorted(df_train['play'].unique()))}
    df_train['sentence'] = df_train.apply(lambda x: x['sentence'].lower(), axis=1)
    df_train['topic'] = df_train.apply(lambda x: TOPICS[x['play']], axis=1)
    df_test['sentence'] = df_test.apply(lambda x: x['sentence'].lower(), axis=1)
    df_test['topic'] = df_test.apply(lambda x: TOPICS[x['play']], axis=1)
    
    target_data, attacker_data = train_test_split(df_train, test_size=.5, random_state=42)
    attacker_data_train, attacker_data_eval = train_test_split(attacker_data, test_size=.1, random_state=42)
    target_data_train, target_data_eval = train_test_split(target_data, test_size=.1, random_state=42)

    attacker_train_path = os.path.join(project_folder, "datasets/shakespeare", "attacker_train.csv")
    attacker_eval_path = os.path.join(project_folder, "datasets/shakespeare", "attacker_eval.csv")
    target_test_path = os.path.join(project_folder, "datasets/shakespeare", "target_test.csv")
    target_eval_path = os.path.join(project_folder, "datasets/shakespeare", "target_eval.csv")
    target_train_path = os.path.join(project_folder, "datasets/shakespeare", "target_train.csv")

    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    df_test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


def load_trustpilot_location(project_folder: str) -> Tuple[str]:
    def _is_english(text: str) -> bool:
        lang, confidence = langid.classify(text)
        return lang == 'en'
    trustpilot_folder = os.path.join(project_folder, "datasets/TrustPilot_location")
    if not os.path.exists(trustpilot_folder):
        with zipfile.ZipFile(os.path.join(project_folder, "datasets/TrustPilot_location.zip"), 'r') as zip_ref:
            zip_ref.extractall(os.path.join(project_folder, "datasets"))
    if not os.path.exists(os.path.join(trustpilot_folder, "Trustpilot.csv")):
        uk_path = f'{trustpilot_folder}/WWW2015/data/united_kingdom.auto-adjusted_gender.NUTS-regions.jsonl/united_kingdom.auto-adjusted_gender.NUTS-regions.jsonl.tmp'
        us_path = f'{trustpilot_folder}/WWW2015/data/united_states.auto-adjusted_gender.geocoded.jsonl/united_states.auto-adjusted_gender.geocoded.jsonl.tmp'
        ger_path = f'{trustpilot_folder}/WWW2015/data/germany.auto-adjusted_gender.NUTS-regions.jsonl/germany.auto-adjusted_gender.NUTS-regions.jsonl.tmp'
        fra_path = f'{trustpilot_folder}/WWW2015/data/france.auto-adjusted_gender.NUTS-regions.jsonl/france.auto-adjusted_gender.NUTS-regions.jsonl.tmp'
        den_path = f'{trustpilot_folder}/WWW2015/data/denmark.auto-adjusted_gender.NUTS-regions.jsonl/denmark.auto-adjusted_gender.NUTS-regions.jsonl.tmp'
        with open(us_path, 'r', encoding='utf8') as f:
            us = [ast.literal_eval(i) for i in f.readlines()]
            us = list(zip(['us']*len(us), us))
        print('Loaded us')
        with open(den_path, 'r', encoding='utf8') as f:
            den = [ast.literal_eval(i) for i in f.readlines()]
            den = list(zip(['den']*len(den), den))
        print('Loaded den')
        with open(uk_path, 'r', encoding='utf8') as f:
            uk = [ast.literal_eval(i) for i in f.readlines()]
            uk = list(zip(['uk']*len(uk), uk))
        print('Loaded uk')
        with open(ger_path, 'r', encoding='utf8') as f:
            ger = [ast.literal_eval(i) for i in f.readlines()]
            ger = list(zip(['ger']*len(ger), ger))
        print('Loaded ger')
        with open(fra_path, 'r', encoding='utf8') as f:
            fra = [ast.literal_eval(i) for i in f.readlines()]
            fra = list(zip(['fra']*len(fra), fra))
        print('Loaded fra')
        all_jsons = us + uk + den + fra + ger
        df_dict = {'sentence': [], 'rating':[], 'country':[]}
        for country, line in all_jsons:
            for review in line['reviews']:                
                if 'rating' in review and len(review['text'])>0:
                    user_text = " ".join(review['text']).lower()
                    if country == 'uk' or country == 'us' or _is_english(user_text):
                        df_dict['sentence'].append(user_text)
                        df_dict['rating'].append(int(review['rating']))
                        df_dict['country'].append(country)
        df = pd.DataFrame.from_dict(df_dict)
        df = df[~df['rating'].isnull()]
        rating_to_code = {1: 0, 2:0, 3:1, 4:2, 5:2}  # Bad, Mixed and Good reviews.
        country_to_code = {'den': 0, 'fra':1, 'ger':2, 'uk':3, 'us':4}
        df['country_code'] = df.apply(lambda row: country_to_code[row['country']], axis=1)
        df['rating_code'] = df.apply(lambda row: rating_to_code[row['rating']], axis=1)
        df.dropna(inplace=True)
        df.to_csv(os.path.join(trustpilot_folder, "Trustpilot.csv"), index=False)
    else:
        df = pd.read_csv(os.path.join(trustpilot_folder, "Trustpilot.csv"))
    # Discarding short sentences and missing data.
    df['n_words'] = df.apply(lambda row: len(row['sentence'].split()), axis=1)
    df = df[df['n_words'] > 10].copy()
    min_country = df.value_counts('country')[-1]
    def _sample_rows(group):
        return group.sample(min(min_country, len(group)))
    df = df.groupby('country', group_keys=False).apply(_sample_rows)

    attacker_train_path = os.path.join(trustpilot_folder, "attacker_train.csv")
    attacker_eval_path = os.path.join(trustpilot_folder, "attacker_eval.csv")
    target_test_path = os.path.join(trustpilot_folder, "target_test.csv")
    target_eval_path = os.path.join(trustpilot_folder, "target_eval.csv")
    target_train_path = os.path.join(trustpilot_folder, "target_train.csv")

    df_rest, df_test = train_test_split(df, test_size=1000, random_state=42)
    attacker_data, target_data = train_test_split(df_rest, test_size=0.5, random_state=42)
    attacker_data_train, attacker_data_eval = train_test_split(attacker_data, test_size=.1, random_state=42)
    target_data_train, target_data_eval = train_test_split(target_data, test_size=.1, random_state=42)
    
    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    df_test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


def load_trustpilot_age(project_folder: str) -> Tuple[str]:
    trustpilot_folder = os.path.join(project_folder, "datasets/trustpilot_age")
    if not os.path.exists(trustpilot_folder):
        with zipfile.ZipFile(os.path.join(project_folder, "datasets/trustpilot_age.zip"), 'r') as zip_ref:
            zip_ref.extractall(os.path.join(project_folder, "datasets"))
    if not os.path.exists(os.path.join(trustpilot_folder, "Trustpilot.csv")):
        uk_path = f'{trustpilot_folder}/WWW2015/data/united_kingdom.auto-adjusted_gender.NUTS-regions.jsonl/united_kingdom.auto-adjusted_gender.NUTS-regions.jsonl.tmp'
        us_path = f'{trustpilot_folder}/WWW2015/data/united_states.auto-adjusted_gender.geocoded.jsonl/united_states.auto-adjusted_gender.geocoded.jsonl.tmp'
        with open(us_path, 'r', encoding='utf8') as f:
            us = [ast.literal_eval(i) for i in f.readlines()]
        with open(uk_path, 'r', encoding='utf8') as f:
            uk = [ast.literal_eval(i) for i in f.readlines()]
        usk = us + uk
        df_dict = {'sentence': [], 'rating':[], 'birth_year': []}
        for line in usk:
            if 'birth_year' in line:
                for review in line['reviews']:                
                    if 'rating' in review and len(review['text'])>0:
                        df_dict['sentence'].append(" ".join(review['text']))
                        df_dict['rating'].append(int(review['rating']))
                        df_dict['birth_year'].append(line['birth_year'])
        df = pd.DataFrame.from_dict(df_dict)
        df = df[~df['birth_year'].isnull()]
        df = df[~df['rating'].isnull()]
        df = df[df['birth_year']>1930]
        df = df[df['birth_year']<2000]
        
        rating_to_code = {1: 0, 2:0, 3:1, 4:2, 5:2}  # Bad, Mixed and Good reviews.
        median_birth = df.birth_year.median()
        age_to_code = lambda x: 0 if int(x) < median_birth - 5 else (1 if int(x) > median_birth + 5 else -1)
        df['age_code'] = df.apply(lambda row: age_to_code(row['birth_year']), axis=1)
        df['rating_code'] = df.apply(lambda row: rating_to_code[row['rating']], axis=1)
        df.dropna(inplace=True)
        df = df[df['age_code']!=-1]
        df.to_csv(os.path.join(trustpilot_folder, "Trustpilot.csv"), index=False)

    # Discarding short sentences and missing data.
    df['n_words'] = df.apply(lambda row: len(row['sentence'].split()), axis=1)
    df = df[df['n_words'] > 10].copy()

    attacker_train_path = os.path.join(trustpilot_folder, "attacker_train.csv")
    attacker_eval_path = os.path.join(trustpilot_folder, "attacker_eval.csv")
    target_test_path = os.path.join(trustpilot_folder, "target_test.csv")
    target_eval_path = os.path.join(trustpilot_folder, "target_eval.csv")
    target_train_path = os.path.join(trustpilot_folder, "target_train.csv")

    df_rest, df_test = train_test_split(df, test_size=5000, random_state=42)
    attacker_data, target_data = train_test_split(df_rest, test_size=0.5, random_state=42)
    attacker_data_train, attacker_data_eval = train_test_split(attacker_data, test_size=1000, random_state=42)
    target_data_train, target_data_eval = train_test_split(target_data, test_size=1000, random_state=42)

    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    df_test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


def load_trustpilot(project_folder: str) -> Tuple[str]:
    trustpilot_folder = os.path.join(project_folder, "datasets/Trustpilot")
    if not os.path.exists(trustpilot_folder):
        with zipfile.ZipFile(os.path.join(project_folder, "datasets/Trustpilot.zip"), 'r') as zip_ref:
            zip_ref.extractall(os.path.join(project_folder, "datasets"))
    if not os.path.exists(os.path.join(trustpilot_folder, "Trustpilot.csv")):
        uk_path = f'{trustpilot_folder}/WWW2015/data/united_kingdom.auto-adjusted_gender.NUTS-regions.jsonl/united_kingdom.auto-adjusted_gender.NUTS-regions.jsonl.tmp'
        us_path = f'{trustpilot_folder}/WWW2015/data/united_states.auto-adjusted_gender.geocoded.jsonl/united_states.auto-adjusted_gender.geocoded.jsonl.tmp'
        with open(us_path, 'r', encoding='utf8') as f:
            us = [ast.literal_eval(i) for i in f.readlines()]
        with open(uk_path, 'r', encoding='utf8') as f:
            uk = [ast.literal_eval(i) for i in f.readlines()]
        usk = us + uk
        df_dict = {'sentence': [], 'rating':[], 'gender': [], 
                   'location':[], 'country':[], 'title': []}
        for line in usk:
            if 'gender' in line:
                for review in line['reviews']:                
                    if 'rating' in review and len(review['text'])>0:
                        df_dict['sentence'].append(" ".join(review['text']))
                        df_dict['title'].append(review['title'])
                        df_dict['rating'].append(int(review['rating']))
                        df_dict['country'].append(line['country'])
                        df_dict['gender'].append(line['gender'])
                        df_dict['location'].append(line['location'])
        df = pd.DataFrame.from_dict(df_dict)
        df = df[~df['gender'].isnull()]
        df = df[~df['rating'].isnull()]
        gender_to_code = {'F':0, 'M': 1}
        rating_to_code = {1: 0, 2:0, 3:1, 4:2, 5:2}  # Bad, Mixed and Good reviews.
        df['gender_code'] = df.apply(lambda row: gender_to_code[row['gender']], axis=1)
        df['rating_code'] = df.apply(lambda row: rating_to_code[row['rating']], axis=1)
        df.dropna(inplace=True)
        df.to_csv(os.path.join(trustpilot_folder, "Trustpilot.csv"), index=False)

    # Discarding short sentences and missing data.
    df['n_words'] = df.apply(lambda row: len(row['sentence'].split()), axis=1)
    df = df[df['n_words'] > 10].copy()

    attacker_train_path = os.path.join(trustpilot_folder, "attacker_train.csv")
    attacker_eval_path = os.path.join(trustpilot_folder, "attacker_eval.csv")
    target_test_path = os.path.join(trustpilot_folder, "target_test.csv")
    target_eval_path = os.path.join(trustpilot_folder, "target_eval.csv")
    target_train_path = os.path.join(trustpilot_folder, "target_train.csv")

    df_rest, df_test = train_test_split(df, test_size=5000, random_state=42)
    attacker_data, target_data = train_test_split(df_rest, test_size=0.5, random_state=42)
    attacker_data_train, attacker_data_eval = train_test_split(attacker_data, test_size=1000, random_state=42)
    target_data_train, target_data_eval = train_test_split(target_data, test_size=1000, random_state=42)
    _, attacker_data_train = train_test_split(attacker_data_train, test_size=100000, random_state=42)
    _, target_data_train = train_test_split(target_data_train, test_size=100000, random_state=42)

    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    df_test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


text_to_label = {
            "ARA": 0,
            "DEU": 1,
            "FRA": 2,
            "HIN": 3,
            "ITA": 4,
            "JPN": 5,
            "KOR": 6,
            "SPA": 7,
            "TEL": 8,
            "TUR": 9,
            "ZHO": 10
        }
label_to_text = {
            0: "ARA",
            1: "DEU",
            2: "FRA",
            3: "HIN",
            4: "ITA",
            5: "JPN",
            6: "KOR",
            7: "SPA",
            8: "TEL",
            9: "TUR",
            10: "ZHO"
        }
def load_toefl(project_folder: str) -> Tuple[str]:
    toefl_folder = os.path.join(project_folder, "datasets/toefl")
    if not os.path.exists(toefl_folder):
        with zipfile.ZipFile(os.path.join(project_folder, "datasets/ETS_Corpus_of_Non-Native_Written_English.zip"), 'r') as zip_ref:
            zip_ref.extractall(os.path.join(project_folder, "datasets"))
        old_name = os.path.join(project_folder, "datasets/ETS_Corpus_of_Non-Native_Written_English")
        os.rename(old_name, toefl_folder)
    if not os.path.exists(os.path.join(toefl_folder, "Toefl.csv")):
        files_folder = os.path.join(toefl_folder, "data/text/responses/tokenized")
        all_files = sorted(glob(files_folder + "/*"))
        index = pd.read_csv(os.path.join(toefl_folder, "data/text/index.csv"))
        index_dev = pd.read_csv(os.path.join(toefl_folder, "data/text/index-dev.csv"), header=None)
        index_train = pd.read_csv(os.path.join(toefl_folder, "data/text/index-training.csv"), header=None)
        index_test = pd.read_csv(os.path.join(toefl_folder, "data/text/index-test.csv"), header=None)
        df_dict = {'sentence': [], 'l1':[], 'l1_code': [], 'topic':[], 'topic_code':[], 
                   'score':[], 'filename':[], 'original_split':[]}
        for filepath in all_files:
            with open(filepath, 'r', encoding='utf8') as f:
                sentences = [s.rstrip() for s in f.readlines() if s != "\n"]
                filename = filepath.split("/")[-1]
                l1 = index[index['Filename']==filename]['Language'].item()
                topic = index[index['Filename']==filename]['Prompt'].item()
                topic_code = int(topic.replace("P", "")) - 1
                score = index[index['Filename']==filename]['Score Level'].item()
                split = 'train'
                if filename in index_dev[0].to_list():  # It has no header. Filename is 1st col.
                    split = 'dev'
                if filename in index_test[0].to_list():
                    split = 'test'
                df_dict['sentence'].extend(sentences)
                df_dict['l1'].extend([l1] * len(sentences))
                df_dict['l1_code'].extend([text_to_label[l1]] * len(sentences))
                df_dict['topic'].extend([topic] * len(sentences))
                df_dict['topic_code'].extend([topic_code] * len(sentences))
                df_dict['score'].extend([score] * len(sentences))
                df_dict['filename'].extend([filename] * len(sentences))
                df_dict['original_split'].extend([split] * len(sentences))
        df = pd.DataFrame.from_dict(df_dict)
        df.to_csv(os.path.join(toefl_folder, "Toefl.csv"), index=False)
    df = pd.read_csv(os.path.join(toefl_folder, "Toefl.csv"))
    df.drop_duplicates(subset=['sentence'], keep='first', inplace=True)

    # Discarding short sentences.
    df['n_words'] = df.apply(lambda row: len(row['sentence'].split()), axis=1)
    df = df[df['n_words'] > 9].copy()

    attacker_train_path = os.path.join(toefl_folder, "attacker_train.csv")
    attacker_eval_path = os.path.join(toefl_folder, "attacker_eval.csv")
    target_test_path = os.path.join(toefl_folder, "target_test.csv")
    target_eval_path = os.path.join(toefl_folder, "target_eval.csv")
    target_train_path = os.path.join(toefl_folder, "target_train.csv")

    target_data_train, attacker_data = train_test_split(df[df['original_split']=='train'].copy(), test_size=.5, random_state=42)
    attacker_data_train, attacker_data_eval = train_test_split(attacker_data, test_size=.1, random_state=42)
    target_data_eval = df[df['original_split']=='dev'].copy()
    df_test = df[df['original_split']=='test'].copy()

    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    df_test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


def load_toefl_full_essays(project_folder: str) -> Tuple[str]:
    toefl_folder = os.path.join(project_folder, "datasets/toefl_full_essays")
    if not os.path.exists(toefl_folder):
        with zipfile.ZipFile(os.path.join(project_folder, "datasets/ETS_Corpus_of_Non-Native_Written_English.zip"), 'r') as zip_ref:
            zip_ref.extractall(os.path.join(project_folder, "datasets"))
        old_name = os.path.join(project_folder, "datasets/ETS_Corpus_of_Non-Native_Written_English")
        os.rename(old_name, toefl_folder)
    if not os.path.exists(os.path.join(toefl_folder, "Toefl.csv")):
        files_folder = os.path.join(toefl_folder, "data/text/responses/tokenized")
        all_files = glob(files_folder + "/*")
        index = pd.read_csv(os.path.join(toefl_folder, "data/text/index.csv"))
        index_dev = pd.read_csv(os.path.join(toefl_folder, "data/text/index-dev.csv"), header=None)
        index_train = pd.read_csv(os.path.join(toefl_folder, "data/text/index-training.csv"), header=None)
        index_test = pd.read_csv(os.path.join(toefl_folder, "data/text/index-test.csv"), header=None)
        df_dict = {'sentence': [], 'l1':[], 'l1_code': [], 'topic':[], 'topic_code':[], 
                   'score':[], 'filename':[], 'original_split':[]}
        for filepath in all_files:
            with open(filepath, 'r', encoding='utf8') as f:
                sentences = " ".join([s.rstrip() for s in f.readlines() if s != "\n"])
                filename = filepath.split("/")[-1]
                l1 = index[index['Filename']==filename]['Language'].item()
                topic = index[index['Filename']==filename]['Prompt'].item()
                topic_code = int(topic.replace("P", "")) - 1
                score = index[index['Filename']==filename]['Score Level'].item()
                split = 'train'
                if filename in index_dev[0].to_list():  # It has no header. Filename is 1st col.
                    split = 'dev'
                if filename in index_test[0].to_list():
                    split = 'test'
                df_dict['sentence'].append(sentences)
                df_dict['l1'].append(l1)
                df_dict['l1_code'].append(text_to_label[l1])
                df_dict['topic'].append(topic)
                df_dict['topic_code'].append(topic_code)
                df_dict['score'].append(score)
                df_dict['filename'].append(filename)
                df_dict['original_split'].append(split)
        df = pd.DataFrame.from_dict(df_dict)
        df.to_csv(os.path.join(toefl_folder, "Toefl.csv"), index=False)
    df = pd.read_csv(os.path.join(toefl_folder, "Toefl.csv"))

    df['n_words'] = df.apply(lambda row: len(row['sentence'].split()), axis=1)
    df['n_chars'] = df.apply(lambda row: len(row['sentence']), axis=1)

    attacker_train_path = os.path.join(toefl_folder, "attacker_train.csv")
    attacker_eval_path = os.path.join(toefl_folder, "attacker_eval.csv")
    target_test_path = os.path.join(toefl_folder, "target_test.csv")
    target_eval_path = os.path.join(toefl_folder, "target_eval.csv")
    target_train_path = os.path.join(toefl_folder, "target_train.csv")

    target_data_train, attacker_data = train_test_split(df[df['original_split']=='train'].copy(), test_size=.5, random_state=42)
    attacker_data_train, attacker_data_eval = train_test_split(attacker_data, test_size=.1, random_state=42)
    target_data_eval = df[df['original_split']=='dev'].copy()
    df_test = df[df['original_split']=='test'].copy()

    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    df_test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


def _make_chunks(df: pd.DataFrame, lines_per_chunk: int=5) -> pd.DataFrame:
    df.sort_values(by='filename', inplace=True)
    chunks = []
    current_file = None
    chunks = {k: [] for k in df.columns}
    
    for index, row in df.iterrows():
        if current_file is None:
            current_line = 1
            current_row = row
            text_chunk = row['sentence']
            current_file = row['filename']
        elif current_line < lines_per_chunk and current_file == row['filename']:
            current_line += 1
            current_row = row
            text_chunk += " " + row['sentence']
        else:  # Either changed file or reached sentence limit: add.
            if current_line == lines_per_chunk:
                for k in df.columns:
                    if k == 'sentence':
                        chunks[k].append(text_chunk)
                    else:
                        chunks[k].append(current_row[k])
            current_line = 1
            current_row = row
            text_chunk = row['sentence']
            current_file = row['filename']
        
    chunk_df = pd.DataFrame(chunks)  
    chunk_df.reset_index(drop=True, inplace=True)
    return chunk_df


def load_pastel_politics_education(project_folder: str) -> Tuple[str]:
    pastel_folder = os.path.join(project_folder, "datasets/Pastel/processed")
    # Doing education politics
    dev = pd.read_csv(os.path.join(pastel_folder, "dev.csv"))
    test = pd.read_csv(os.path.join(pastel_folder, "test.csv"))
    train = pd.read_csv(os.path.join(pastel_folder, "train.csv"))
    
    delete_infrequent = ["NoSchoolingCompleted", "NurserySchoolTo8thGrade", "SomeHighSchool,NoDiploma", "Doctorate", "Master"]
    dev = dev[~dev['education'].isin(delete_infrequent)]
    test = test[~test['education'].isin(delete_infrequent)]
    train = train[~train['education'].isin(delete_infrequent)]

    politics_to_code = {'LeftWing': 0, 'Centrist':1, 'RightWing':2}
    education_to_code = {'Bachelor': 0, 'NoDegree':1, 'TradeOrTechnicalOrVocationalTraining':2, 'HighSchool':3, 'Edu-AssociateDegree':4}
    dev['education_code'] = dev.apply(lambda x: education_to_code[x['education']] , axis=1)
    dev['politics_code'] = dev.apply(lambda x: politics_to_code[x['politics']] , axis=1)
    test['education_code'] = test.apply(lambda x: education_to_code[x['education']] , axis=1)
    test['politics_code'] = test.apply(lambda x: politics_to_code[x['politics']] , axis=1)
    train['education_code'] = train.apply(lambda x: education_to_code[x['education']] , axis=1)
    train['politics_code'] = train.apply(lambda x: politics_to_code[x['politics']] , axis=1)

    attacker_data_train, target_data_train = train_test_split(train, test_size=.5, random_state=42)
    attacker_data_eval, target_data_eval = train_test_split(dev, test_size=.5, random_state=42)

    pastel_politics_education = os.path.join(project_folder, "datasets/pastel_politics_education")
    os.makedirs(pastel_politics_education, exist_ok=True)
    attacker_train_path = os.path.join(pastel_politics_education, "attacker_train.csv")
    attacker_eval_path = os.path.join(pastel_politics_education, "attacker_eval.csv")
    target_test_path = os.path.join(pastel_politics_education, "target_test.csv")
    target_eval_path = os.path.join(pastel_politics_education, "target_eval.csv")
    target_train_path = os.path.join(pastel_politics_education, "target_train.csv")

    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


def load_toefl_chunks(project_folder: str) -> Tuple[str]:
    toefl_folder = os.path.join(project_folder, "datasets/toefl_chunks")
    if not os.path.exists(toefl_folder):
        with zipfile.ZipFile(os.path.join(project_folder, "datasets/ETS_Corpus_of_Non-Native_Written_English.zip"), 'r') as zip_ref:
            zip_ref.extractall(os.path.join(project_folder, "datasets"))
        old_name = os.path.join(project_folder, "datasets/ETS_Corpus_of_Non-Native_Written_English")
        os.rename(old_name, toefl_folder)
    if not os.path.exists(os.path.join(toefl_folder, "Toefl.csv")):
        files_folder = os.path.join(toefl_folder, "data/text/responses/tokenized")
        all_files = sorted(glob(files_folder + "/*"))
        index = pd.read_csv(os.path.join(toefl_folder, "data/text/index.csv"))
        index_dev = pd.read_csv(os.path.join(toefl_folder, "data/text/index-dev.csv"), header=None)
        index_train = pd.read_csv(os.path.join(toefl_folder, "data/text/index-training.csv"), header=None)
        index_test = pd.read_csv(os.path.join(toefl_folder, "data/text/index-test.csv"), header=None)
        df_dict = {'sentence': [], 'l1':[], 'l1_code': [], 'topic':[], 'topic_code':[], 
                   'score':[], 'filename':[], 'original_split':[]}
        for filepath in all_files:
            with open(filepath, 'r', encoding='utf8') as f:
                sentences = [s.rstrip() for s in f.readlines() if s != "\n"]
                filename = filepath.split("/")[-1]
                l1 = index[index['Filename']==filename]['Language'].item()
                topic = index[index['Filename']==filename]['Prompt'].item()
                topic_code = int(topic.replace("P", "")) - 1
                score = index[index['Filename']==filename]['Score Level'].item()
                split = 'train'
                if filename in index_dev[0].to_list():  # It has no header. Filename is 1st col.
                    split = 'dev'
                if filename in index_test[0].to_list():
                    split = 'test'
                df_dict['sentence'].extend(sentences)
                df_dict['l1'].extend([l1] * len(sentences))
                df_dict['l1_code'].extend([text_to_label[l1]] * len(sentences))
                df_dict['topic'].extend([topic] * len(sentences))
                df_dict['topic_code'].extend([topic_code] * len(sentences))
                df_dict['score'].extend([score] * len(sentences))
                df_dict['filename'].extend([filename] * len(sentences))
                df_dict['original_split'].extend([split] * len(sentences))
        df = pd.DataFrame.from_dict(df_dict)
        df.to_csv(os.path.join(toefl_folder, "Toefl.csv"), index=False)
    df = pd.read_csv(os.path.join(toefl_folder, "Toefl.csv"))

    df = _make_chunks(df)

    target_data_train, attacker_data = train_test_split(df[df['original_split']=='train'].copy(), test_size=.5, random_state=42)
    attacker_data_train, attacker_data_eval = train_test_split(attacker_data, test_size=.1, random_state=42)
    target_data_eval = df[df['original_split']=='dev'].copy()
    df_test = df[df['original_split']=='test'].copy()

    attacker_train_path = os.path.join(toefl_folder, "attacker_train.csv")
    attacker_eval_path = os.path.join(toefl_folder, "attacker_eval.csv")
    target_test_path = os.path.join(toefl_folder, "target_test.csv")
    target_eval_path = os.path.join(toefl_folder, "target_eval.csv")
    target_train_path = os.path.join(toefl_folder, "target_train.csv")

    attacker_data_train.to_csv(attacker_train_path, index=False)
    attacker_data_eval.to_csv(attacker_eval_path, index=False)
    target_data_train.to_csv(target_train_path, index=False)
    target_data_eval.to_csv(target_eval_path, index=False)
    df_test.to_csv(target_test_path, index=False)
    return attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path


if __name__ == "__main__":
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)
    if args['dataset'].lower() == "shakespeare":
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_shakespeare(args['project_folder'])
    elif args['dataset'].lower() == "pastel_politics_education":
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_pastel_politics_education(args['project_folder'])
    elif args['dataset'].lower() == "toefl":
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_toefl(args['project_folder'])
    elif args['dataset'].lower() == "toefl_full_essays":
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_toefl_full_essays(args['project_folder'])
    elif args['dataset'].lower() == "toefl_chunks":
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_toefl_chunks(args['project_folder'])
    elif args['dataset'].lower() == "trustpilot":
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_trustpilot(args['project_folder'])
    elif args['dataset'].lower() == "trustpilot_location":
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_trustpilot_location(args['project_folder'])
    elif args['dataset'].lower() == "trustpilot_age":
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_trustpilot_age(args['project_folder'])
    else:
        attacker_train_path, attacker_eval_path, target_train_path, target_eval_path, target_test_path = load_app_reviews(args['project_folder'])
    print(f"Saved {attacker_train_path}")
    print(f"Saved {attacker_eval_path}")
    print(f"Saved {target_train_path}")
    print(f"Saved {target_eval_path}")
    print(f"Saved {target_test_path}")
