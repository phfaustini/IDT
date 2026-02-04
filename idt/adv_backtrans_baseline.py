import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'
import argparse
import random
import json
import time
from typing import List
from pprint import pprint

import torch
import pandas as pd
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
from transformers import AutoTokenizer, BartForConditionalGeneration, pipeline

import sentence_quality_utils as su


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="shakespeare")
    parser.add_argument("--translator_path", type=str, default="/mnt/sdd/PrivacyAttack/BackTrans/models/shakespeare/3/translator/final_model")
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--experiment_name", type=str, default="0")
    parser.add_argument("--model_name_target", type=str, default="distilroberta-base")
    parser.add_argument("--project_folder", type=str, default="/mnt/sdd/PrivacyAttack/privacy_attack")
    parser.add_argument("--run_sentence_metrics", type=int, default=0)
    return parser


def get_output_folder(args: dict) -> str:
    return os.path.join(args['project_folder'],
                        "experiments",
                        args['dataset'],
                        args['experiment_name'])


def attack_texts(args: dict, texts: List[str]) -> List[str]:
    texts = ['backtrans ' + s for s in texts]
    translator_model = BartForConditionalGeneration.from_pretrained(args['translator_path'])
    translator_model.to(args['device'])
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-base")

    pipe = pipeline(task='text2text-generation', model=translator_model, tokenizer=tokenizer, device=args['device'], truncation=True, max_new_tokens=1024)
    results_trans_en = pipe(texts)
    results_trans_en = [r['generated_text'] for r in results_trans_en]
    return results_trans_en


def run_baseline(args: dict) -> pd.DataFrame:
    start = time.time()
    experiment_folder = os.path.join(get_output_folder(args), "adv_backtrans_attack")
    os.makedirs(experiment_folder, exist_ok=True)
    target_predictions_path = os.path.join(get_output_folder(args), "target", "df_original_predictions.csv")
    df = pd.read_csv(target_predictions_path)
    print("Test set size:", df.shape[0])
    TPs = df[(df["y_pred_utility"]==df["y_true_utility"]) &
             (df["y_pred_privacy"]==df["y_true_privacy"])].copy()
    print("True positives only:", TPs.shape[0])

    print(f"Attacking!")
    args_json = os.path.join(experiment_folder, "args_adv_backtrans.json")
    with open(args_json, 'w') as f:
        f.write(json.dumps(args, indent=4, sort_keys=True))

    attacked_texts = attack_texts(args, TPs["text"].to_list())

    # Querying privacy.
    tokenizer = AutoTokenizer.from_pretrained(args['model_name_target'], device=torch.device(args['device']))
    model_path = os.path.join(get_output_folder(args), "target/privacy")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(torch.device(args['device']))
    nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, device=torch.device(args['device']), max_length=1024, truncation=True)
    results = nlp(attacked_texts)
    perturbed_output_privacy = np.array([int(r['label'].replace("LABEL_", "")) for r in results])

    # Querying utility.
    model_path = os.path.join(get_output_folder(args), "target/utility")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(torch.device(args['device']))
    nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, device=torch.device(args['device']), max_length=1024, truncation=True)
    results = nlp(attacked_texts)
    perturbed_output_utility = np.array([int(r['label'].replace("LABEL_", "")) for r in results])
    
    TPs['perturbed_output_privacy'] = perturbed_output_privacy
    TPs['perturbed_output_utility'] = perturbed_output_utility
    TPs['perturbed_text'] = attacked_texts
    TPs['original_text'] = TPs['text']
    TPs.drop(columns=['y_pred_utility', 'y_pred_privacy', 'text'], inplace=True)
    TPs.to_csv(os.path.join(experiment_folder, f"adv_backtrans.csv"), index=False)
    end = time.time()
    print(f"Elapsed time: {(end - start):.2f} seconds")
    return TPs


def save_attack_metrics(df: pd.DataFrame, args: dict) -> dict:
    experiment_folder = os.path.join(get_output_folder(args), "adv_backtrans_attack")
    summary_filepath = os.path.join(experiment_folder, f"summary_adv_backtrans.json")
    metrics_dict = {}
    df = df[df['original_text']!=df['perturbed_text']]  # Only those which an adv sentence was found.
    attack_success = df[(df["perturbed_output_privacy"] != df["y_true_privacy"]) &
                        (df["perturbed_output_utility"] == df["y_true_utility"])].shape[0]
    success_privacy = df[df["perturbed_output_privacy"] != df["y_true_privacy"]].shape[0]
    success_utility= df[df["perturbed_output_utility"] == df["y_true_utility"]].shape[0]
    total_rows = df.shape[0]
    summary_dict = {"attack_success": 0 if total_rows == 0 else attack_success / total_rows,
                    "success_privacy": 0 if total_rows == 0 else success_privacy / total_rows,
                    "success_utility": 0 if total_rows == 0 else success_utility / total_rows,
                    "attack_success (raw)": attack_success,
                    "success_privacy (raw)": success_privacy,
                    "success_utility (raw)": success_utility,
                    "Total number of sentences": total_rows}
    metrics_dict["Adversarial summary"] = summary_dict
    with open(summary_filepath, 'w') as f:
        f.write(json.dumps(metrics_dict, indent=4, sort_keys=True))
    return metrics_dict


def run_sentence_quality(args):
    experiment_folder = os.path.join(get_output_folder(args), "adv_backtrans_attack")
    df_path = os.path.join(experiment_folder, f"adv_backtrans.csv")
    df = pd.read_csv(df_path)
    df = df[df['original_text']!=df['perturbed_text']]  # Only those which an adv sentence was found.
    reconstructed_sentences = df["perturbed_text"].to_list()
    original_sentences = df["original_text"].to_list()
    results_dict = su.compare_sentences(original_sentences, reconstructed_sentences)
    sentence_quality_filepath = os.path.join(experiment_folder, f"sentence_quality.json")
    with open(sentence_quality_filepath, 'w') as f:
        f.write(json.dumps(results_dict, indent=4, sort_keys=True))


if __name__ == "__main__":
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)

    if args['run_sentence_metrics']:
        run_sentence_quality(args)
    else:
        adv_backtrans_df = run_baseline(args)
        save_attack_metrics(adv_backtrans_df, args)