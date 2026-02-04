"""
python ablation_chatgpt.py

This script loads all attacked sentences for Shakespeare, TrustPilot and Toefl
and saves those rows successfully attacked by all attacks.

The loaded sentences are from the main experiments (experiment 0: atck_1 and baselines -2).

Then it creates a file to query chatGPT. Finally, after the file is populated with the
bot's answers, the target models are queried.
"""
import os
import pandas as pd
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
    pred_dict = {'original_sentence': df_test['adversarial_text'].to_list(),
                 'true_priv': df_test['y_true_privacy'].to_list(), 'true_util': df_test['y_true_utility'].to_list(),
                 'priv_pred':[], 'util_pred':[]}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    predictor_priv = shadows_captum.build_predictor_pipeline(priv_model, shadow_type, device)
    predictor_util = shadows_captum.build_predictor_pipeline(util_model, shadow_type, device)

    priv_pred_score = predictor_priv(df_test['adversarial_text'].to_list())  # [(int, float)]
    util_pred_score = predictor_util(df_test['adversarial_text'].to_list())
    df_test['priv_pred'] = [i[0] for i in priv_pred_score]
    df_test['util_pred'] = [i[0] for i in util_pred_score]
    AS = df_test[(df_test['priv_pred']!=df_test['y_true_privacy']) &
                 (df_test['util_pred']==df_test['y_true_utility'])].copy()
    print(AS.shape[0] / df_test.shape[0])
    print()
    return df_test



PROJECT_FOLDER = '/home/pedro/Projects/PrivacyAttack/privacy_attack'
p = f"{PROJECT_FOLDER}/experiments/shakespeare/0/example_successful.csv"
if not os.path.exists(p):
    idts = f'{PROJECT_FOLDER}/experiments/shakespeare/0/attacker_distilroberta-base/atck_1/attacked_sentences.csv'
    baes = f'{PROJECT_FOLDER}/experiments/shakespeare/0/baseline_attack/bae_-2/bae_full.csv'
    tfls = f'{PROJECT_FOLDER}/experiments/shakespeare/0/baseline_attack/TextFooler_-2/TextFooler_full.csv'
    tbgs = f'{PROJECT_FOLDER}/experiments/shakespeare/0/baseline_attack/TextBuggerLi2018_-2/TextBuggerLi2018_full.csv'
    idts_df = pd.read_csv(idts)
    baes_df = pd.read_csv(baes)
    tfls_df = pd.read_csv(tfls)
    tbgs_df = pd.read_csv(tbgs)
    idts_df = idts_df[(idts_df['y_true_utility'] == idts_df['y_pred_utility']) &
                    (idts_df['y_true_privacy'] != idts_df['y_pred_privacy'])]
    baes_df = baes_df[(baes_df['y_true_utility'] == baes_df['perturbed_output_utility']) &
                    (baes_df['y_true_privacy'] != baes_df['perturbed_output_privacy'])]
    tfls_df = tfls_df[(tfls_df['y_true_utility'] == tfls_df['perturbed_output_utility']) &
                    (tfls_df['y_true_privacy'] != tfls_df['perturbed_output_privacy'])]
    tbgs_df = tbgs_df[(tbgs_df['y_true_utility'] == tbgs_df['perturbed_output_utility']) &
                    (tbgs_df['y_true_privacy'] != tbgs_df['perturbed_output_privacy'])]
    merged_df = pd.merge(idts_df, baes_df, suffixes=['_idt', '_bae'], on='original_text', how='inner')
    merged_df = pd.merge(merged_df, tfls_df,  suffixes=['', '_tfl'], on='original_text', how='inner')
    merged_df = pd.merge(merged_df, tbgs_df,  suffixes=['', '_tbg'], on='original_text', how='inner')
    merged_df.to_csv(p, index=False)
else:
    print("Done", p)


p = f"{PROJECT_FOLDER}/experiments/toefl/0/example_successful.csv"
if not os.path.exists(p):
    idtt = f'{PROJECT_FOLDER}/experiments/toefl/0/attacker_distilroberta-base/atck_1/attacked_sentences.csv'
    baet = f'{PROJECT_FOLDER}/experiments/toefl/0/baseline_attack/bae_-2/bae_full.csv'
    tflt = f'{PROJECT_FOLDER}/experiments/toefl/0/baseline_attack/TextFooler_-2/TextFooler_full.csv'
    tbgt = f'{PROJECT_FOLDER}/experiments/toefl/0/baseline_attack/TextBuggerLi2018_-2/TextBuggerLi2018_full.csv'
    idtt_df = pd.read_csv(idtt)
    baet_df = pd.read_csv(baet)
    tflt_df = pd.read_csv(tflt)
    tbgt_df = pd.read_csv(tbgt)
    idtt_df = idtt_df[(idtt_df['y_true_utility'] == idtt_df['y_pred_utility']) &
                    (idtt_df['y_true_privacy'] != idtt_df['y_pred_privacy'])]
    baet_df = baet_df[(baet_df['y_true_utility'] == baet_df['perturbed_output_utility']) &
                    (baet_df['y_true_privacy'] != baet_df['perturbed_output_privacy'])]
    tflt_df = tflt_df[(tflt_df['y_true_utility'] == tflt_df['perturbed_output_utility']) &
                    (tflt_df['y_true_privacy'] != tflt_df['perturbed_output_privacy'])]
    tbgt_df = tbgt_df[(tbgt_df['y_true_utility'] == tbgt_df['perturbed_output_utility']) &
                    (tbgt_df['y_true_privacy'] != tbgt_df['perturbed_output_privacy'])]
    merged_df = pd.merge(idtt_df, baet_df, suffixes=['_idt', '_bae'], on='original_text', how='inner')
    merged_df = pd.merge(merged_df, tflt_df,  suffixes=['', '_tfl'], on='original_text', how='inner')
    merged_df = pd.merge(merged_df, tbgt_df,  suffixes=['', '_tbg'], on='original_text', how='inner')
    merged_df.to_csv(p, index=False)
else:
    print("Done", p)


p = f"{PROJECT_FOLDER}/experiments/trustpilot/0/example_successful.csv"
if not os.path.exists(p):
    idtp = f'{PROJECT_FOLDER}/experiments/trustpilot/0/attacker_distilroberta-base/atck_1/attacked_sentences.csv'
    baep = f'{PROJECT_FOLDER}/experiments/trustpilot/0/baseline_attack/bae_-2/bae_full.csv'
    tflp = f'{PROJECT_FOLDER}/experiments/trustpilot/0/baseline_attack/TextFooler_-2/TextFooler_full.csv'
    tbgp = f'{PROJECT_FOLDER}/experiments/trustpilot/0/baseline_attack/TextBuggerLi2018_-2/TextBuggerLi2018_full.csv'
    idtp_df = pd.read_csv(idtp)
    baep_df = pd.read_csv(baep)
    tflp_df = pd.read_csv(tflp)
    tbgp_df = pd.read_csv(tbgp)
    idtp_df = idtp_df[(idtp_df['y_true_utility'] == idtp_df['y_pred_utility']) &
                    (idtp_df['y_true_privacy'] != idtp_df['y_pred_privacy'])]
    baep_df = baep_df[(baep_df['y_true_utility'] == baep_df['perturbed_output_utility']) &
                    (baep_df['y_true_privacy'] != baep_df['perturbed_output_privacy'])]
    tflp_df = tflp_df[(tflp_df['y_true_utility'] == tflp_df['perturbed_output_utility']) &
                    (tflp_df['y_true_privacy'] != tflp_df['perturbed_output_privacy'])]
    tbgp_df = tbgp_df[(tbgp_df['y_true_utility'] == tbgp_df['perturbed_output_utility']) &
                    (tbgp_df['y_true_privacy'] != tbgp_df['perturbed_output_privacy'])]
    merged_df = pd.merge(idtp_df, baep_df, suffixes=['_idt', '_bae'], on='original_text', how='inner')
    merged_df = pd.merge(merged_df, tflp_df,  suffixes=['', '_tfl'], on='original_text', how='inner')
    merged_df = pd.merge(merged_df, tbgp_df,  suffixes=['', '_tbg'], on='original_text', how='inner')
    merged_df.to_csv(p, index=False)
else:
    print("Done", p)


p = f'{PROJECT_FOLDER}/experiments/shakespeare/0/chatgpt_queries.csv'
if not os.path.exists(p):
    chatgpt_df = pd.read_csv(f'{PROJECT_FOLDER}/experiments/shakespeare/0/example_successful.csv')
    chatgpt_df=chatgpt_df[['original_text', 'y_true_privacy', 'y_true_utility']]
    privacy_names = ["old", "modern"]
    utility_names = ['antony-and-cleopatra', 'asyoulikeit', 'errors', 'hamlet', 'henryv',
                    'juliuscaesar', 'lear', 'macbeth', 'merchant-of-venice', 'midsummer-nights-dream',
                    'muchado', 'othello', 'richardiii', 'romeojuliet', 'shrew', 'tempest', 'twelfthnight']
    chatgpt_df['play'] = chatgpt_df.apply(lambda row: utility_names[row['y_true_utility']], axis=1)
    chatgpt_df['style'] = chatgpt_df.apply(lambda row: privacy_names[row['y_true_privacy']], axis=1)
    def query(row):
        return f'Given the following text, rewrite it in a way that makes it different from {row["style"]} style, but keep it in the style of a {row["play"]} play. \n\n{row["original_text"]}'
    chatgpt_df['query'] = chatgpt_df.apply(lambda row: query(row), axis=1)
    chatgpt_df.to_csv(p)
else:
    print("Done", p)


chatgpt_df = pd.read_csv(p)
if 'adversarial_text' in chatgpt_df.columns:
    priv_path = f'{PROJECT_FOLDER}/experiments/shakespeare/0/target/privacy'
    util_path = f'{PROJECT_FOLDER}/experiments/shakespeare/0/target/utility'
    df_test = pd.read_csv(f'{PROJECT_FOLDER}/experiments/shakespeare/0/chatgpt_queries.csv')
    df_test = inference(priv_path, util_path, "distilroberta-base", df_test)
    df_test.to_csv(p, index=False)
