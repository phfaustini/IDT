import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'
#os.environ["TRANSFORMERS_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
import random
import argparse
import json
import time
from typing import Tuple, List, Dict
from pprint import pprint

import numpy as np
import transformers
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
from textattack.datasets import Dataset
from textattack.models.wrappers import HuggingFaceModelWrapper
from textattack.attack_recipes.textfooler_jin_2019 import TextFoolerJin2019
from textattack.attack_recipes.textbugger_li_2018 import TextBuggerLi2018
from textattack.attack_recipes.a2t_yoo_2021 import A2TYoo2021
from textattack.attack_recipes.bae_garg_2019 import BAEGarg2019
from textattack import Attacker, AttackArgs


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query_budget", type=int, default=10)
    parser.add_argument("--dataset", type=str, default="shakespeare")
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--experiment_name", type=str, default="0")
    parser.add_argument("--log_to_csv", type=str, default="log_recipe.csv")
    parser.add_argument("--project_folder", type=str, default="/home/pedro/Projects/PrivacyAttack/privacy_attack")
    parser.add_argument("--attack_shadow", type=int, default=0)
    parser.add_argument("--model_name_shadow", type=str, default="distilroberta-base")
    parser.add_argument("--model_name_target", type=str, default="distilroberta-base")
    return parser


def get_output_folder(args: dict) -> str:
    return os.path.join(args['project_folder'],
                        "experiments",
                        args['dataset'],
                        args['experiment_name'])


########### Load, prepare, attack ###########
def wrap_HuggingFaceModelWrapper(df: pd.DataFrame, args: dict) -> Tuple[HuggingFaceModelWrapper, Dataset]:
    data = list(zip(df['text'].to_list(), df['y_true_privacy'].to_list()))
    dataset = Dataset(data, shuffle=False)

    if args['attack_shadow']:
        model_dir_priv = os.path.join(get_output_folder(args), "attacker_distilroberta-base/privacy")
        tokenizer = transformers.AutoTokenizer.from_pretrained(args['model_name_shadow'], model_max_length=512)
    else:
        model_dir_priv = os.path.join(get_output_folder(args), "target/privacy")
        tokenizer = transformers.AutoTokenizer.from_pretrained(args['model_name_target'], model_max_length=512)
    model_priv = transformers.AutoModelForSequenceClassification.from_pretrained(model_dir_priv)
    return HuggingFaceModelWrapper(model_priv, tokenizer), dataset


def _merge_tps_attack(TPs: pd.DataFrame, output_filepath: str):
    """This function merges the TPs dataframe, which contains the
    text alongside the predicted labels by the victim, and the
    adversarial texts and predictions from TextAttack.
    """

    atck = pd.read_csv(output_filepath)
    atck["original_text"] = atck.apply(lambda row: row['original_text'].replace("[[", "").replace("]]", ""), axis=1)
    atck["perturbed_text"] = atck.apply(lambda row: row['perturbed_text'].replace("[[", "").replace("]]", ""), axis=1)
    df_concat = pd.concat([TPs.reset_index(drop=True),atck.reset_index(drop=True)], axis=1)
    return df_concat


def run_baseline(args: dict, recipe: str="TextFoolerJin2019") -> pd.DataFrame:
    start = time.time()
    experiment_folder = os.path.join(get_output_folder(args), "baseline_attack", f"{recipe}_{args['query_budget']}")
    os.makedirs(experiment_folder, exist_ok=True)
    target_predictions_path = os.path.join(get_output_folder(args), "target", "df_original_predictions.csv")
    df = pd.read_csv(target_predictions_path)
    print("Test set size:", df.shape[0])
    TPs = df[(df["y_pred_utility"]==df["y_true_utility"]) &
             (df["y_pred_privacy"]==df["y_true_privacy"])].copy()
    print("True positives only:", TPs.shape[0])
    TPs  =TPs[TPs["text"]!='123456789021312']
    print("True positives only:", TPs.shape[0])
    model_wrapper, dataset = wrap_HuggingFaceModelWrapper(TPs, args)

    # Preparing recipe.
    if recipe.lower() == "a2t":
        attack = A2TYoo2021.build(model_wrapper)
    elif recipe.lower().startswith('textbugger'):
        attack = TextBuggerLi2018.build(model_wrapper)
    elif recipe.lower().startswith('bae'):
        attack = BAEGarg2019.build(model_wrapper)
    else:
        attack = TextFoolerJin2019.build(model_wrapper)

    # Attacking privacy.
    print(f"Attacking with {recipe}")
    args_json = os.path.join(experiment_folder, "args_textattack.json")
    with open(args_json, 'w') as f:
        f.write(json.dumps(args, indent=4, sort_keys=True))
    
    output_filepath = os.path.join(experiment_folder, args["log_to_csv"].replace("recipe", recipe))
    summary_filepath = os.path.join(experiment_folder, f"summary_{recipe}.json")
    p = False if args['device']=='cpu' else True
    query_budget = args['query_budget'] if args['query_budget'] > 0 else None
    attack_args = AttackArgs(num_examples=TPs.shape[0],
                             query_budget=query_budget,
                             parallel=p,
                             shuffle=False,
                             log_to_csv=output_filepath,
                             log_summary_to_json=summary_filepath)
    attacker = Attacker(attack, dataset, attack_args)
    print(recipe)
    attack_results = attacker.attack_dataset()
    df_concat = _merge_tps_attack(TPs, output_filepath)
    df_concat['perturbed_output_privacy'] = df_concat['perturbed_output'].copy()
    df_concat.drop(columns=['perturbed_output', 'original_output', 'ground_truth_output', 'original_score', 'perturbed_score', 'text'], inplace=True)


    tokenizer = AutoTokenizer.from_pretrained(args['model_name_target'], device=torch.device(args['device']))
    if args['attack_shadow']:  # Query against privacy target too!
        # Filtering only those row which deceived the privacy shadow.
        df_concat = df_concat[df_concat['y_true_privacy']!=df_concat['perturbed_output_privacy']]
        model_path = os.path.join(get_output_folder(args), "target/privacy")
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.to(torch.device(args['device']))
        nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, device=torch.device(args['device']), max_length=512, truncation=True)
        results = nlp(df_concat['perturbed_text'].to_list())
        df_concat['perturbed_output_privacy'] = np.array([int(r['label'].replace("LABEL_", "")) for r in results])

    # Querying utility.
    model_path = os.path.join(get_output_folder(args), "target/utility")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(torch.device(args['device']))
    nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, device=torch.device(args['device']), max_length=512, truncation=True)
    results = nlp(df_concat['perturbed_text'].to_list())
    df_concat['perturbed_output_utility'] = np.array([int(r['label'].replace("LABEL_", "")) for r in results])
    
    df_concat.to_csv(os.path.join(experiment_folder, f"{recipe}_full.csv"), index=False)
    end = time.time()
    print(f"Elapsed time {recipe}: {(end - start):.2f} seconds")
    return df_concat


def save_attack_metrics(df: pd.DataFrame, args: dict, recipe: str) -> dict:
    experiment_folder = os.path.join(get_output_folder(args), "baseline_attack", f"{recipe}_{args['query_budget']}")
    summary_filepath = os.path.join(experiment_folder, f"summary_{recipe}.json")
    with open(summary_filepath, 'r') as f:
        metrics_dict = json.load(f)
    df = df[df['original_text']!=df['perturbed_text']]  # Only those which an adv sentence was found.
    attack_success = df[(df["perturbed_output_privacy"] != df["y_true_privacy"]) &
                        (df["perturbed_output_utility"] == df["y_true_utility"])].shape[0]
    success_privacy = df[df["perturbed_output_privacy"] != df["y_true_privacy"]].shape[0]
    success_utility= df[df["perturbed_output_utility"] == df["y_true_utility"]].shape[0]
    avg_num_queries = df['num_queries'].mean()
    total_rows = df.shape[0]
    summary_dict = {"recipe": recipe,
                    "attack_success": 0 if total_rows == 0 else attack_success / total_rows,
                    "success_privacy": 0 if total_rows == 0 else success_privacy / total_rows,
                    "success_utility": 0 if total_rows == 0 else success_utility / total_rows,
                    "attack_success (raw)": attack_success,
                    "success_privacy (raw)": success_privacy,
                    "success_utility (raw)": success_utility,
                    "Total number of sentences": total_rows,
                    "Avg num queries": avg_num_queries}
    metrics_dict["Adversarial summary"] = summary_dict
    with open(summary_filepath, 'w') as f:
        f.write(json.dumps(metrics_dict, indent=4, sort_keys=True))
    return metrics_dict


if __name__ == "__main__":
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)

    #a2t_df = run_baseline(args, "a2t")
    #save_attack_metrics(a2t_df, args, "a2t")

    bae_df = run_baseline(args, "bae")
    save_attack_metrics(bae_df, args, "bae")

    textfooler_df = run_baseline(args, "TextFooler")
    save_attack_metrics(textfooler_df, args, "TextFooler")

    textbugger_df = run_baseline(args, "TextBuggerLi2018")
    save_attack_metrics(textbugger_df, args, "TextBuggerLi2018")
