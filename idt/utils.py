import os
import random
from typing import Dict
from typing import Tuple

import torch
import numpy as np
import pandas as pd
from pandas import DataFrame


def make_deterministic():
    np.random.seed(42)
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)


def get_output_folder(args: dict) -> str:
    return os.path.join(args['project_folder'], "experiments", args['dataset'], args['experiment_name'])


def get_output_folder_shadow(args: dict) -> str:
    shadow_type = args['shadow_type'].replace("/", "_")  # prajjwal1/bert-tiny -> prajjwal1_bert-tiny
    p = os.path.join(get_output_folder(args), f"attacker_{shadow_type}")
    os.makedirs(p, exist_ok=True)
    return p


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

    if dataset.lower() == "pastel_politics_education" and not flip_privacy_utility:
        return {"privacy": "politics_code", "utility": "education_code", "text": "sentence", "dataset": dataset}
    if dataset.lower() == "pastel_politics_education" and flip_privacy_utility:
        return {"privacy": "education_code", "utility": "politics_code", "text": "sentence", "dataset": dataset}


def load_data(project_folder: str, dataset: str="app_reviews", debug=0) -> Tuple[DataFrame]:
    attacker_train_path = os.path.join(project_folder, f"datasets/{dataset.lower()}", "attacker_train.csv")
    attacker_eval_path = os.path.join(project_folder, f"datasets/{dataset.lower()}", "attacker_eval.csv")
    target_train_path = os.path.join(project_folder, f"datasets/{dataset.lower()}", "target_train.csv")
    target_eval_path = os.path.join(project_folder, f"datasets/{dataset.lower()}", "target_eval.csv")
    target_test_path = os.path.join(project_folder, f"datasets/{dataset.lower()}", "target_test.csv")
    attacker_train_df = pd.read_csv(attacker_train_path).sample(100) if debug else pd.read_csv(attacker_train_path)
    attacker_eval_df = pd.read_csv(attacker_eval_path).sample(100) if debug else pd.read_csv(attacker_eval_path)
    target_train_df = pd.read_csv(target_train_path).sample(100) if debug else pd.read_csv(target_train_path)
    target_test_df = pd.read_csv(target_test_path).sample(100) if debug else pd.read_csv(target_test_path)
    target_eval_df = pd.read_csv(target_eval_path).sample(100) if debug else pd.read_csv(target_eval_path)
    return target_train_df, target_eval_df, target_test_df, attacker_train_df, attacker_eval_df