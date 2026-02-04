import argparse
import os
from pprint import pprint

import pandas as pd


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_folder", type=str, default="/mnt/sdd/PrivacyAttack/privacy_attack")
    parser.add_argument("--sample_size", type=int, default=20)
    return parser


def get_output_folder(args: dict) -> str:
    return os.path.join(args['project_folder'], "human_eval")


def get_class_description(dataset: str, df: pd.DataFrame) -> str:
    trustpilot = {0: 'bad', 1: 'average', 2: 'good'}
    toefl = {0: "broad or specific knowledge", 1:"enjoy life", 2:"helping their communities", 3:'product advertisements',
             4:'cars', 5:'travel guide', 6:'students and learning', 7:'success and risk'}
    dataset = toefl if dataset == 'toefl' else trustpilot
    df['utility_description'] = df.apply(lambda x: dataset[x['y_true_utility']], axis=1)
    return df

def get_sentences(args: dict, dataset: str) -> pd.DataFrame:
    idt_path = os.path.join(args['project_folder'], 'experiments', dataset, '0/attacker_distilroberta-base/atck_1/attacked_sentences.csv')
    advbacktrans_path = os.path.join(args['project_folder'], 'experiments', dataset, '0/adv_backtrans_attack/adv_backtrans.csv')
    txtfooler_path = os.path.join(args['project_folder'], 'experiments', dataset, '0/baseline_attack/TextFooler_-2/TextFooler_full.csv')
    idt = pd.read_csv(idt_path).add_suffix('_idt').rename(columns={'original_text_idt':'original_text'})
    adv = pd.read_csv(advbacktrans_path).add_suffix('_adv').rename(columns={'original_text_adv':'original_text', 'perturbed_output_privacy_adv':'y_pred_privacy_adv', 'perturbed_output_utility_adv':'y_pred_utility_adv', 'perturbed_text_adv':'adversarial_text_adv'})
    tfl = pd.read_csv(txtfooler_path).drop(columns=['y_pred_privacy', 'y_pred_utility', 'num_queries', 'result_type']).add_suffix('_tfl').rename(columns={'original_text_tfl':'original_text','perturbed_output_privacy_tfl':'y_pred_privacy_tfl', 'perturbed_output_utility_tfl':'y_pred_utility_tfl', 'perturbed_text_tfl':'adversarial_text_tfl'})

    # Keeping successful attacks.
    idt = idt[(idt['y_true_utility_idt'] == idt['y_pred_utility_idt'])&
              (idt['y_true_privacy_idt'] != idt['y_pred_privacy_idt'])]
    adv = adv[(adv['y_true_utility_adv'] == adv['y_pred_utility_adv'])&
              (adv['y_true_privacy_adv'] != adv['y_pred_privacy_adv'])]
    tfl = tfl[(tfl['y_true_utility_tfl'] == tfl['y_pred_utility_tfl'])&
              (tfl['y_true_privacy_tfl'] != tfl['y_pred_privacy_tfl'])]
    inner_join = idt.merge(adv, on='original_text', suffixes=['', ''])
    inner_join = inner_join.merge(tfl, on='original_text', suffixes=['', '']).rename(columns={'y_true_utility_idt':'y_true_utility', 'y_true_privacy_idt':'y_true_privacy'})
    inner_join = get_class_description(dataset, inner_join)
    r = inner_join[['original_text', 'utility_description', 'y_true_utility', 'y_true_privacy', 'adversarial_text_idt', 'y_pred_privacy_idt', 'adversarial_text_adv', 'y_pred_privacy_adv','adversarial_text_tfl', 'y_pred_privacy_tfl']]
    return r


if __name__ == "__main__":
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)
    HUMAN_EVAL_FOLDER = get_output_folder(args)
    
    DATASETS = "toefl", "trustpilot_age", 'trustpilot'
    for dataset in DATASETS:
        os.makedirs(os.path.join(HUMAN_EVAL_FOLDER, dataset), exist_ok=True)
        inner_join = get_sentences(args, dataset)
        inner_join.to_csv(os.path.join(HUMAN_EVAL_FOLDER, dataset, 'inner_join.csv'), index=False)
        inner_join.sample(args['sample_size']).to_csv(os.path.join(HUMAN_EVAL_FOLDER, dataset, f'inner_join_sample{args["sample_size"]}.csv'), index=False)
