import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'
import argparse
import random
import json
from pprint import pprint
from typing import Dict, List
from tqdm.auto import tqdm

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from pandas import DataFrame
from torch.utils.data import DataLoader
from torch.optim import AdamW
from evaluate import load
from transformers import AutoTokenizer, BartForSequenceClassification, pipeline



random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default='cuda')
    parser.add_argument("--dataset", type=str, default='shakespeare')
    parser.add_argument("--project_folder", type=str, default="/mnt/sdd/PrivacyAttack/BackTrans")
    return parser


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


def load_tokenised_dataset(args: dict, dataset_folder: str, tokenizer) -> Dataset:
    def tokenize_function(examples):
        source_en_prompt = ['backtrans ' + s for s in examples['source_en']]
        english_ids = tokenizer(source_en_prompt, padding='longest', max_length=512, truncation=True, return_tensors="pt")
        trans_ids = tokenizer(examples['trans_en'], padding='longest', max_length=512, truncation=True, return_tensors="pt")
        longest_seq_trans = trans_ids['input_ids'].shape[1]
        longest_seq_en = english_ids['input_ids'].shape[1]
        if longest_seq_trans > longest_seq_en:  # Padding en texts to match ên seq len.
            english_ids = tokenizer(source_en_prompt, padding="max_length", max_length=longest_seq_trans, truncation=True, return_tensors="pt")
        elif longest_seq_en > longest_seq_trans:  # Padding ên texts to match en seq len.
            trans_ids = tokenizer(examples['trans_en'], padding="max_length", max_length=longest_seq_en, truncation=True, return_tensors="pt")
        return {'english_ids': english_ids["input_ids"], 'english_mask': english_ids["attention_mask"],
                'trans_ids': trans_ids["input_ids"], 'trans_mask': trans_ids["attention_mask"],
                'labels': examples["labels"]}
    attacker_eval_path = os.path.join(dataset_folder, 'attacker_eval.csv')
    attacker_train_path = os.path.join(dataset_folder, 'attacker_train.csv')
    df_train = pd.read_csv(attacker_train_path)
    df_eval = pd.read_csv(attacker_eval_path)
    df_train['split'] = 'train'
    df_eval['split'] = 'eval'
    df_full = pd.concat((df_train, df_eval))
    if args['debug'] == 1:
        df_full = df_full.sample(1000)
    text_en_column = get_columns_by_dataset(args['dataset'])['text']
    text_trans_column = text_en_column + "_en"
    privacy_column = get_columns_by_dataset(args['dataset'])['privacy']

    df_full[text_en_column] = df_full[text_en_column].apply(lambda s: s.lower())
    df_full[text_trans_column] = df_full[text_trans_column].apply(lambda s: s.lower())

    hf_ds = Dataset.from_pandas(DataFrame.from_dict({'source_en': df_full[text_en_column].tolist(), 'split': df_full['split'].tolist(), 'trans_en': df_full[text_trans_column].tolist(), 'labels': df_full[privacy_column].tolist()}))
    tokenized_ds = hf_ds.map(tokenize_function, batched=True, batch_size=len(hf_ds))
    train_ds = tokenized_ds.filter(lambda x: x["split"] == 'train')
    eval_ds = tokenized_ds.filter(lambda x: x["split"] == 'eval')
    eval_ds.set_format("torch")
    train_ds.set_format("torch")
    return train_ds, eval_ds


def test_classification(adv_model, eval_dataloader, device):
    metric = load("accuracy")
    adv_model.eval()
    adv_model.to(device)
    for batch in eval_dataloader:
        batch_trans = {'input_ids': batch['english_ids'].to(device), 'attention_mask': batch['english_mask'].to(device), 'labels': batch['labels'].to(device), 'output_hidden_states': True}
        with torch.no_grad():
            logits = adv_model(**batch_trans).logits
        predictions = torch.argmax(logits.detach().cpu(), dim=-1)
        metric.add_batch(predictions=predictions, references=batch["labels"].cpu())
    return metric.compute()


def train_loop(args, train_dataloader, eval_dataloader):
    MODEL_FOLDER = os.path.join(args['project_folder'], 'models', args['dataset'])
    device = args['device'] if torch.cuda.is_available() else torch.device("cpu")
    use_amp = True if torch.cuda.is_available() else False
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    num_training_steps = args['epochs'] * len(train_dataloader)
    progress_bar = tqdm(range(num_training_steps))

    num_labels = train_dataloader.dataset['labels'].unique().numel()
    adv_model = BartForSequenceClassification.from_pretrained('facebook/bart-base', num_labels=2)
    adv_model.to(device)
    optimizer_adv = AdamW(adv_model.parameters(), lr=args['lr'])
    criterion_adv = nn.CrossEntropyLoss()

    for epoch in range(args['epochs']):
        adv_model.train()
        for batch in train_dataloader:
            batch_trans = {'input_ids': batch['english_ids'].to(device), 'attention_mask': batch['english_mask'].to(device), 'output_hidden_states': True}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):    
                logits_adv = adv_model(**batch_trans).logits
                loss_adv = criterion_adv(logits_adv.view(-1, num_labels).to(device), batch['labels'].view(-1).to(device))
            train_predictions = torch.argmax(logits_adv.detach().cpu(), dim=-1)
            correct = (train_predictions == batch['labels'].detach().cpu()).float().sum()
            train_acc = correct / train_predictions.numel()

            scaler.scale(loss_adv).backward()
            scaler.step(optimizer_adv)
            scaler.update()
            optimizer_adv.zero_grad()

            progress_bar.set_description(f"Train loss (adv): {loss_adv.item():.4f} | Train acc (adv): {train_acc.item():.4f}")
            progress_bar.update(1)
        os.makedirs(os.path.join(MODEL_FOLDER, 'adv'), exist_ok=True)
        adv_path = os.path.join(MODEL_FOLDER, 'adv', f'chkp_{epoch}.pth')
        torch.save(adv_model.state_dict(), adv_path)
        #adv_model.load_state_dict(torch.load(adv_path))
        #adv_model.save_pretrained(adv_path) 
        #adv_model = BartForSequenceClassification.from_pretrained(adv_path) 
        #adv_model = BartForSequenceClassification.from_pretrained('facebook/bart-base', num_labels=2)
        print(test_classification(adv_model, eval_dataloader, device))


if __name__ == '__main__':
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)

    DATASET_FOLDER = os.path.join(args['project_folder'], 'datasets', args['dataset'])
    tokenizer = AutoTokenizer.from_pretrained('facebook/bart-base')
    tokenized_train, tokenized_eval = load_tokenised_dataset(args, DATASET_FOLDER, tokenizer)
    
    train_dataloader = DataLoader(tokenized_train, shuffle=True, batch_size=args['batch_size'])
    eval_dataloader = DataLoader(tokenized_eval, batch_size=args['batch_size'])
    train_loop(args, train_dataloader, eval_dataloader)
