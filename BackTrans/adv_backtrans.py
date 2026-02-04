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
from transformers import MarianMTModel, MarianTokenizer, pipeline

import utils


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-2)
    parser.add_argument("--device", type=str, default='cuda:0')
    parser.add_argument("--dataset", type=str, default='shakespeare')
    parser.add_argument("--project_folder", type=str, default="/mnt/sdd/PrivacyAttack/BackTrans")
    return parser


def load_tokenised_dataset(args: dict, dataset_folder: str, tokenizer) -> Dataset:
    def tokenize_function(examples):
        english_ids = tokenizer(examples['source_en'], padding='longest', max_length=512, truncation=True, return_tensors="pt")
        french_ids = tokenizer(examples['sentence_fr'], padding='longest', max_length=512, truncation=True, return_tensors="pt")
        longest_seq_fr = french_ids['input_ids'].shape[1]
        longest_seq_en = english_ids['input_ids'].shape[1]
        if longest_seq_fr > longest_seq_en:  # Padding en texts to match fr seq len.
            english_ids = tokenizer(examples['source_en'], padding="max_length", max_length=longest_seq_fr, truncation=True, return_tensors="pt")
        elif longest_seq_en > longest_seq_fr:  # Padding fr texts to match en seq len.
            french_ids = tokenizer(examples['sentence_fr'], padding="max_length", max_length=longest_seq_en, truncation=True, return_tensors="pt")
        return {'english_ids': english_ids["input_ids"], 'english_mask': english_ids["attention_mask"],
                'french_ids': french_ids["input_ids"], 'french_mask': french_ids["attention_mask"],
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
    text_en_column = utils.get_columns_by_dataset(args['dataset'])['text']
    text_fr_column = text_en_column + "_fr"
    privacy_column = utils.get_columns_by_dataset(args['dataset'])['privacy']
    hf_ds = Dataset.from_pandas(DataFrame.from_dict({'source_en': df_full[text_en_column].tolist(), 'split': df_full['split'].tolist(), 'sentence_fr': df_full[text_fr_column].tolist(), 'labels': df_full[privacy_column].tolist()}))
    tokenized_ds = hf_ds.map(tokenize_function, batched=True, batch_size=len(hf_ds))
    train_ds = tokenized_ds.filter(lambda x: x["split"] == 'train')
    eval_ds = tokenized_ds.filter(lambda x: x["split"] == 'eval')
    eval_ds.set_format("torch")
    train_ds.set_format("torch")
    return train_ds, eval_ds


def weights_init(m):
    try:
        if hasattr(m, "weight"):
            m.weight.data.uniform_(-0.5, 0.5)
    except Exception:
        pass  #print('warning: failed in weights_init for %s.weight' % m._get_name())
    try:
        if hasattr(m, "bias"):
            m.bias.data.uniform_(-0.5, 0.5)
    except Exception:
        pass

class BartClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(
        self,
        input_dim: int,
        inner_dim: int,
        num_classes: int,
        pooler_dropout: float,
    ):
        super().__init__()
        self.dense = nn.Linear(input_dim, inner_dim)
        self.dropout = nn.Dropout(p=pooler_dropout)
        self.out_proj = nn.Linear(inner_dim, num_classes)
        self.apply(weights_init)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size = hidden_states.shape[0]  # [batch size, max_len, 512]
        hidden_states = hidden_states.view(batch_size, -1)  # [batch size, max_len * 512]
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.dense(hidden_states)
        hidden_states = torch.tanh(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.out_proj(hidden_states)
        return hidden_states


def test_classification(adv_model, translator_model, eval_dataloader, device):
    metric = load("accuracy")
    adv_model.eval()
    translator_model.eval()
    for batch in eval_dataloader:
        batch_trans = {'input_ids': batch['french_ids'].to(device), 'attention_mask': batch['french_mask'].to(device), 'labels': batch['english_ids'].to(device), 'output_hidden_states': True}
        with torch.no_grad():
            outputs_trans = translator_model(**batch_trans)
            #hidden_states_mean = sum(outputs_trans.decoder_hidden_states) / len(outputs_trans.decoder_hidden_states)
            logits = adv_model(outputs_trans.decoder_hidden_states[-1])
        predictions = torch.argmax(logits, dim=-1)
        metric.add_batch(predictions=predictions, references=batch["labels"])
    return metric.compute()


def train_loop(args, train_dataloader, eval_dataloader):
    MODEL_FOLDER = os.path.join(args['project_folder'], 'models', args['dataset'])
    device = torch.device(args['device']) if torch.cuda.is_available() else torch.device("cpu")
    num_training_steps = args['epochs'] * len(train_dataloader)
    progress_bar = tqdm(range(num_training_steps))

    translator_model = MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-fr-en')
    translator_model.to(device)
    translator_model.train()
    optimizer_trans = AdamW(translator_model.parameters(), lr=args['lr'])

    input_dim = train_dataloader.dataset['french_ids'].shape[1] * 512
    n_classes = len(set(train_dataloader.dataset['labels']))
    adv_model = BartClassificationHead(input_dim, 512, n_classes, 0.1)
    adv_model.to(device)
    optimizer_adv = AdamW(adv_model.parameters(), lr=args['lr'])
    criterion_adv = nn.CrossEntropyLoss()

    for epoch in range(args['epochs']):
        adv_model.train()
        translator_model.train()
        for batch in train_dataloader:
            optimizer_adv.zero_grad()
            optimizer_trans.zero_grad()
            batch_trans = {'input_ids': batch['french_ids'].to(device), 'attention_mask': batch['french_mask'].to(device), 'labels': batch['english_ids'].to(device), 'output_hidden_states': True}
            outputs_trans = translator_model(**batch_trans)  # Learning Fr -> En

            #hidden_states_mean = sum(outputs_trans.decoder_hidden_states) / len(outputs_trans.decoder_hidden_states)
            last_hidden_state = outputs_trans.decoder_hidden_states[-1]
            outputs_adv = adv_model(last_hidden_state.detach())
            loss_adv = criterion_adv(outputs_adv, batch['labels'].to(device))
            loss_adv.backward()
            optimizer_adv.step()

            if epoch > 5:  # Let adv train alone for the first few epochs.
                outputs_adv = adv_model(last_hidden_state)  # Not calling detach for translator.
                loss_adv = criterion_adv(outputs_adv, batch['labels'].to(device))
                loss_trans = outputs_trans.loss - args['alpha'] * loss_adv
                loss_trans.backward()
                optimizer_trans.step()

            progress_bar.set_description(f"Train loss (adv): {loss_adv.item()}")
            progress_bar.update(1)
        os.makedirs(os.path.join(MODEL_FOLDER, 'translator'), exist_ok=True)
        os.makedirs(os.path.join(MODEL_FOLDER, 'adv'), exist_ok=True)
        translator_model.save_pretrained(os.path.join(MODEL_FOLDER, 'translator', f'chkp_{epoch}')) 
        torch.save(adv_model.state_dict(), os.path.join(MODEL_FOLDER, 'adv', f'chkp_{epoch}.pth'))
        #the_model = TheModelClass(*args, **kwargs)
        #the_model.load_state_dict(torch.load(PATH))
        print(test_classification(adv_model, translator_model, eval_dataloader, device))
    translator_model.save_pretrained(os.path.join(MODEL_FOLDER, 'translator', 'final_model')) 


def analyse_back_trans(args: dict, eval_dataloader):
    MODEL_FOLDER = os.path.join(args['project_folder'], 'models', args['dataset'])
    translator_backward = MarianMTModel.from_pretrained(os.path.join(MODEL_FOLDER, 'translator', f'final_model'))
    tokenizer_backward = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-fr-en')

    # Passing French through backward translator
    fr_texts = tokenizer_backward.batch_decode(eval_dataloader.dataset['french_ids'], skip_special_tokens=True)
    device = torch.device(args['device']) if torch.cuda.is_available() else torch.device("cpu")
    pipe = pipeline(task='translation_fr_to_en', model=translator_backward, tokenizer=tokenizer_backward, device=device)
    results_fr_en = pipe(fr_texts, src_lang='fr', tgt_lang='en')
    results_fr_en = [r['translation_text'] for r in results_fr_en]

    EVAL_FOLDER = os.path.join(args['project_folder'], 'evaluation')
    os.makedirs(EVAL_FOLDER, exist_ok=True)
    pd.DataFrame.from_dict({'source_en': eval_dataloader.dataset['source_en'], 'back_en':results_fr_en}).to_csv(os.path.join(EVAL_FOLDER, f"{args['dataset']}_eval_backtrans.csv"), index=False)
    metrics = utils.compare_sentences(eval_dataloader.dataset['source_en'], results_fr_en)
    with open(os.path.join(EVAL_FOLDER, f"{args['dataset']}_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)
    return metrics


if __name__ == '__main__':
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)

    DATASET_FOLDER = os.path.join(args['project_folder'], 'datasets', args['dataset'])
    tokenizer = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-fr-en')
    tokenized_train, tokenized_eval = load_tokenised_dataset(args, DATASET_FOLDER, tokenizer)
    
    train_dataloader = DataLoader(tokenized_train, shuffle=True, batch_size=args['batch_size'])
    eval_dataloader = DataLoader(tokenized_eval, batch_size=args['batch_size'])
    train_loop(args, train_dataloader, eval_dataloader)
    if args['debug'] == 0:
        print("Analysing back trans texts from eval set...")
        metrics = analyse_back_trans(args, eval_dataloader)
        pprint(metrics)
