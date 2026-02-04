"""
This script loads the shadow models, and run them through
the test set.
"""
import torch
import pandas as pd
from pandas import DataFrame
from transformers import AutoModelForSequenceClassification

import shadows_captum as shadows_captum
from utils import get_columns_by_dataset



def inference(priv_path: str, util_path: str, shadow_type: str, df_test: DataFrame):
    dataset = priv_path.split("/")[-4]
    print(dataset)
    priv_model = AutoModelForSequenceClassification.from_pretrained(priv_path)
    util_model = AutoModelForSequenceClassification.from_pretrained(util_path)
    cols = get_columns_by_dataset(dataset)
    pred_dict = {'original_sentence': df_test[cols['text']].to_list(),
                 'true_priv': df_test[cols['privacy']].to_list(), 'true_util': df_test[cols['utility']].to_list(),
                 'priv_pred':[], 'util_pred':[]}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    predictor_priv = shadows_captum.build_predictor_pipeline(priv_model, shadow_type, device)
    predictor_util = shadows_captum.build_predictor_pipeline(util_model, shadow_type, device)

    priv_pred_score = predictor_priv(df_test[cols['text']].to_list())  # [(int, float)]
    util_pred_score = predictor_util(df_test[cols['text']].to_list())
    pred_dict['priv_pred'] = [i[0] for i in priv_pred_score]
    pred_dict['util_pred'] = [i[0] for i in util_pred_score]
    pred_df = DataFrame.from_dict(pred_dict)
    df_original_predictions_path = priv_path.replace('e/privacy', 'e/df_original_predictions.csv')
    pred_df.to_csv(df_original_predictions_path, index=False)
    TPs = pred_df[(pred_df['priv_pred']==pred_df['true_priv']) &
                  (pred_df['util_pred']==pred_df['true_util'])]
    print(TPs.shape[0] / df_test.shape[0])
    print()

if __name__ == "__main__":
    PROJECT_FOLDER = '/scratch/yp42/PrivacyAttack/privacy_attack' # '/home/pedro/Projects/PrivacyAttack/privacy_attack'
    priv_path = f'{PROJECT_FOLDER}/experiments/trustpilot_location/0/attacker_distilroberta-base/privacy'
    util_path = f'{PROJECT_FOLDER}/experiments/trustpilot_location/0/attacker_distilroberta-base/utility'
    df_test = pd.read_csv(f'{PROJECT_FOLDER}/datasets/trustpilot_location/target_test.csv')
    inference(priv_path, util_path, "distilroberta-base", df_test)

    priv_path = f'{PROJECT_FOLDER}/experiments/trustpilot_age/0/attacker_distilroberta-base/privacy'
    util_path = f'{PROJECT_FOLDER}/experiments/trustpilot_age/0/attacker_distilroberta-base/utility'
    df_test = pd.read_csv(f'{PROJECT_FOLDER}/datasets/trustpilot_age/target_test.csv')
    inference(priv_path, util_path, "distilroberta-base", df_test)

    priv_path = f'{PROJECT_FOLDER}/experiments/shakespeare/0/attacker_distilroberta-base/privacy'
    util_path = f'{PROJECT_FOLDER}/experiments/shakespeare/0/attacker_distilroberta-base/utility'
    df_test = pd.read_csv(f'{PROJECT_FOLDER}/datasets/shakespeare/target_test.csv')
    inference(priv_path, util_path, "distilroberta-base", df_test)

    priv_path = f'{PROJECT_FOLDER}/experiments/trustpilot/0/attacker_distilroberta-base/privacy'
    util_path = f'{PROJECT_FOLDER}/experiments/trustpilot/0/attacker_distilroberta-base/utility'
    df_test = pd.read_csv(f'{PROJECT_FOLDER}/datasets/trustpilot/target_test.csv')
    inference(priv_path, util_path, "distilroberta-base", df_test)

    priv_path = f'{PROJECT_FOLDER}/experiments/toefl/0/attacker_distilroberta-base/privacy'
    util_path = f'{PROJECT_FOLDER}/experiments/toefl/0/attacker_distilroberta-base/utility'
    df_test = pd.read_csv(f'{PROJECT_FOLDER}/datasets/toefl/target_test.csv')
    inference(priv_path, util_path, "distilroberta-base", df_test)

    priv_path = f'{PROJECT_FOLDER}/experiments/toefl_chunks/0/attacker_distilroberta-base/privacy'
    util_path = f'{PROJECT_FOLDER}/experiments/toefl_chunks/0/attacker_distilroberta-base/utility'
    df_test = pd.read_csv(f'{PROJECT_FOLDER}/datasets/toefl_chunks/target_test.csv')
    inference(priv_path, util_path, "distilroberta-base", df_test)
