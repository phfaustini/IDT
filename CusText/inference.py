"""
python inference.py

This script loads all attacked sentences for CusText
and the target models are queried.
"""
import os
from glob import glob
import pandas as pd
import torch
import pandas as pd
from pandas import DataFrame
from transformers import AutoModelForSequenceClassification

from typing import List, Tuple, Callable, Any, Dict

import torch
from pandas import DataFrame
from transformers import AutoTokenizer, pipeline




def get_columns_by_dataset(dataset: str="app_reviews", flip_privacy_utility: bool=False) -> Dict[str, str]:
    if dataset.lower() == "app_reviews" and not flip_privacy_utility:
        return {"privacy": "sentiment", "utility": "topic", "text": "review", "dataset": dataset}
    if dataset.lower() == "app_reviews" and flip_privacy_utility:
        return {"privacy": "topic", "utility": "sentiment", "text": "review", "dataset": dataset}
    
    if dataset.lower() == "shakespeare" and not flip_privacy_utility:
        return {"privacy": "style", "utility": "topic", "text": "sentence", "dataset": dataset}
    if dataset.lower() == "shakespeare" and flip_privacy_utility:
        return {"privacy": "topic", "utility": "style", "text": "sentence", "dataset": dataset}
    
    if dataset.lower().startswith("toefl") and not flip_privacy_utility:
        return {"privacy": "l1_code", "utility": "topic_code", "text": "sentence", "dataset": dataset}
    if dataset.lower().startswith("toefl") and flip_privacy_utility:
        return {"privacy": "topic_code", "utility": "l1_code", "text": "sentence", "dataset": dataset}

    if dataset.lower() == "trustpilot" and not flip_privacy_utility:
        return {"privacy": "gender_code", "utility": "rating_code", "text": "sentence", "dataset": dataset}
    if dataset.lower() == "trustpilot" and flip_privacy_utility:
        return {"privacy": "rating_code", "utility": "gender_code", "text": "sentence", "dataset": dataset}

    if dataset.lower() == "trustpilot_location" and not flip_privacy_utility:
        return {"privacy": "country_code", "utility": "rating_code", "text": "sentence", "dataset": dataset}
    if dataset.lower() == "trustpilot_location" and flip_privacy_utility:
        return {"privacy": "rating_code", "utility": "country_code", "text": "sentence", "dataset": dataset}

    if dataset.lower() == "trustpilot_age" and not flip_privacy_utility:
        return {"privacy": "age_code", "utility": "rating_code", "text": "sentence", "dataset": dataset}
    if dataset.lower() == "trustpilot_age" and flip_privacy_utility:
        return {"privacy": "rating_code", "utility": "age_code", "text": "sentence", "dataset": dataset}


class PredictorT():
    def __init__(self, pipe) -> None:
        self.pipe = pipe
    def __call__(self, texts):
        # [[{'label': 'LABEL_1', 'score': 0.9804248213768005}]] -> [1]
        #return np.array([int(pred[0]['label'].split("_")[1]) for pred in self.pipe(texts)])
        """
        preds = [[{'label': 'LABEL_0', 'score': 0.3637578785419464}],
                 [{'label': 'LABEL_0', 'score': 0.38817882537841797}],
                 [{'label': 'LABEL_0', 'score': 0.3776628375053406}],
                 [{'label': 'LABEL_0', 'score': 0.37668633460998535}]]
        """
        preds = self.pipe(texts)
        """
        return: [(0, 0.3637578785419464),
                 (0, 0.38817882537841797),
                 (0, 0.3776628375053406),
                 (0, 0.37668633460998535)]
        """
        return [(int(pred[0]['label'].split("_")[1]), pred[0]['score']) for pred in self.pipe(texts)]


def build_predictor_pipeline(model: Callable, model_name: str, device: str='cuda') -> PredictorT:
    model.to(device)
    pipe_model = pipeline("text-classification", model=model,
                          tokenizer=AutoTokenizer.from_pretrained(model_name, device=device),
                          max_length=512, truncation=True, top_k=1, device=device)
    return PredictorT(pipe_model)


def inference(priv_path: str, util_path: str, shadow_type: str, df_test: DataFrame):
    dataset = priv_path.split("/")[-4]
    print(dataset)
    priv_model = AutoModelForSequenceClassification.from_pretrained(priv_path)
    util_model = AutoModelForSequenceClassification.from_pretrained(util_path)
    cols = get_columns_by_dataset(dataset)
    pred_dict = {'adversarial_sentence': df_test[cols['text']].to_list(),
                 'true_priv': df_test[cols['privacy']].to_list(), 'true_util': df_test[cols['utility']].to_list(),
                 'priv_pred':[], 'util_pred':[]}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    predictor_priv = build_predictor_pipeline(priv_model, shadow_type, device)
    predictor_util = build_predictor_pipeline(util_model, shadow_type, device)

    priv_pred_score = predictor_priv(df_test[cols['text']].to_list())  # [(int, float)]
    util_pred_score = predictor_util(df_test[cols['text']].to_list())
    pred_dict['priv_pred'] = [i[0] for i in priv_pred_score]
    pred_dict['util_pred'] = [i[0] for i in util_pred_score]
    pred_dict = pd.DataFrame.from_dict(pred_dict)
    AS = pred_dict[(pred_dict['priv_pred']!=pred_dict['true_priv']) &
                   (pred_dict['util_pred']==pred_dict['true_util'])].copy()
    print(AS.shape[0] / pred_dict.shape[0])
    print()
    return pred_dict



PROJECT_FOLDER = '/scratch/yp42/PrivacyAttack/privacy_attack' #'/home/pedro/Projects/PrivacyAttack/privacy_attack'
paths = sorted(glob('/scratch/yp42/PrivacyAttack/CusText/privatized_dataset/*/glove.6B.50d/conservative/*/target_test.csv'))
for df_dataset_path in paths:
    dataset = df_dataset_path.split("/")[-5]
    results_path = df_dataset_path.replace('_test', '_results')
    if not os.path.exists(results_path):
        priv_path = f'{PROJECT_FOLDER}/experiments/{dataset}/0/target/privacy'
        util_path = f'{PROJECT_FOLDER}/experiments/{dataset}/0/target/utility'
        df_test = pd.read_csv(df_dataset_path)
        df_test = inference(priv_path, util_path, "distilroberta-base", df_test)
        df_test.to_csv(results_path, index=False)
    