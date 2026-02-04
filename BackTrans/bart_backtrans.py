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
from transformers import AutoTokenizer, BartForConditionalGeneration, pipeline

import utils


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--experiment_name", type=str, default="3")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default='cuda')
    parser.add_argument("--dataset", type=str, default='shakespeare')
    parser.add_argument("--project_folder", type=str, default="/mnt/sdd/PrivacyAttack/BackTrans")
    return parser


def get_output_folder(args: dict) -> str:
    return os.path.join(args['project_folder'], 'models', args['dataset'], args['experiment_name'])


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
    text_en_column = utils.get_columns_by_dataset(args['dataset'])['text']
    text_trans_column = text_en_column + "_en"
    privacy_column = utils.get_columns_by_dataset(args['dataset'])['privacy']

    df_full[text_en_column] = df_full[text_en_column].apply(lambda s: s.lower())
    df_full[text_trans_column] = df_full[text_trans_column].apply(lambda s: s.lower())

    hf_ds = Dataset.from_pandas(DataFrame.from_dict({'source_en': df_full[text_en_column].tolist(), 'split': df_full['split'].tolist(), 'trans_en': df_full[text_trans_column].tolist(), 'labels': df_full[privacy_column].tolist()}))
    # https://huggingface.co/docs/datasets/use_dataset#tokenize-text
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
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.dense(hidden_states)
        hidden_states = torch.tanh(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.out_proj(hidden_states)
        return hidden_states


def test_classification(adv_model, translator_model, eval_dataloader, device):
    acc = load("accuracy")
    adv_model.eval()
    translator_model.eval()
    trans_loss, i = 0, 0
    for batch in eval_dataloader:
        batch_trans = {'input_ids': batch['english_ids'].to(device), 'attention_mask': batch['english_mask'].to(device), 'labels': batch['trans_ids'].to(device), 'output_hidden_states': True}
        with torch.no_grad():
            outputs_trans = translator_model(**batch_trans)
            last_hidden_state = outputs_trans.decoder_hidden_states[-1]
            trans_loss += outputs_trans.loss.detach().cpu().item()
            i += 1
            #  https://github.com/huggingface/transformers/blob/v4.39.3/src/transformers/models/bart/modeling_bart.py#L1909
            eos_mask = batch['english_ids'].to(device).eq(translator_model.config.eos_token_id).to(last_hidden_state.device)
            sentence_representation = last_hidden_state[eos_mask, :].view(last_hidden_state.size(0), -1, last_hidden_state.size(-1))[
                :, -1, :
            ]
            logits = adv_model(sentence_representation.detach())
        predictions = torch.argmax(logits.detach().cpu(), dim=-1)
        acc.add_batch(predictions=predictions, references=batch["labels"].cpu())
    acc = acc.compute()
    trans_loss /= i
    return {'adv_accuracy':acc['accuracy'], 'translator_loss': trans_loss}


def train_loop(args, train_dataloader, eval_dataloader):
    OUTPUT_FOLDER = get_output_folder(args)
    device = args['device'] if torch.cuda.is_available() else torch.device("cpu")
    use_amp = True if torch.cuda.is_available() else False
    scaler_trans = torch.cuda.amp.GradScaler(enabled=use_amp)
    scaler_adv = torch.cuda.amp.GradScaler(enabled=use_amp)
    num_training_steps = args['epochs'] * len(train_dataloader)
    progress_bar = tqdm(range(num_training_steps))

    translator_model = BartForConditionalGeneration.from_pretrained("facebook/bart-base")
    translator_model.to(device)
    translator_model.train()
    optimizer_trans = AdamW(translator_model.parameters(), lr=args['lr'])

    num_labels = train_dataloader.dataset['labels'].unique().numel()
    print("num_labels",num_labels)
    adv_model = BartClassificationHead(768, 768, num_labels, 0.1)
    adv_model.to(device)
    optimizer_adv = AdamW(adv_model.parameters(), lr=args['lr'])
    criterion_adv = nn.CrossEntropyLoss()

    for epoch in range(args['epochs']):
        adv_model.train()
        translator_model.train()
        for batch in train_dataloader:
            loss_adv = np.inf
            optimizer_adv.zero_grad()
            optimizer_trans.zero_grad()
            batch_trans = {'input_ids': batch['english_ids'].to(device), 'attention_mask': batch['english_mask'].to(device), 'labels': batch['trans_ids'].to(device), 'output_hidden_states': True}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):    
                outputs_trans = translator_model(**batch_trans)
            last_hidden_state = outputs_trans.decoder_hidden_states[-1]
            eos_mask = batch['english_ids'].to(device).eq(translator_model.config.eos_token_id).to(last_hidden_state.device)
            sentence_representation = last_hidden_state[eos_mask, :].view(last_hidden_state.size(0), -1, last_hidden_state.size(-1))[
                :, -1, :
            ]
            # Epochs 0-9 epochs: adv only
            # Epochs 10-19: translator only
            # Rest: both
            if epoch < 30 or epoch > 39:  # Let adv train alone for the first few epochs and from 20th epoch onwards.
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):    
                    logits_adv = adv_model(sentence_representation.detach())
                    loss_adv = criterion_adv(logits_adv.view(-1, num_labels).to(device), batch['labels'].view(-1).to(device))
                train_predictions = torch.argmax(logits_adv.detach().cpu(), dim=-1)
                correct = (train_predictions == batch['labels'].detach().cpu()).float().sum()
                train_acc = (correct / train_predictions.numel()).item()

                scaler_adv.scale(loss_adv).backward()
                scaler_adv.step(optimizer_adv)
                scaler_adv.update()
                optimizer_adv.zero_grad()
                loss_adv = loss_adv.item()

            if epoch >= 30:  # Start trans train alone, then adv
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):    
                    logits_adv = adv_model(sentence_representation)  # Not calling detach for translator.
                    if epoch > 39:  # Both losses
                        loss_adv = criterion_adv(logits_adv.view(-1, num_labels).to(device), batch['labels'].view(-1).to(device))
                        loss_trans = outputs_trans.loss - args['alpha'] * loss_adv
                        loss_adv = loss_adv.item()
                    else:  # Translator alone at the beginning.
                        loss_trans = outputs_trans.loss
                scaler_trans.scale(loss_trans).backward()
                scaler_trans.step(optimizer_trans)
                scaler_trans.update()
                loss_trans = outputs_trans.loss.detach().cpu().item()
            else:
                loss_trans = np.inf

            progress_bar.set_description(f"Epoch {epoch} | Train loss (trans): {loss_trans:.4f} | Train loss (adv): {loss_adv:.4f} | Train acc (adv): {train_acc:.4f}")
            progress_bar.update(1)
        os.makedirs(os.path.join(OUTPUT_FOLDER, 'translator'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_FOLDER, 'adv'), exist_ok=True)
        #translator_model.save_pretrained(os.path.join(OUTPUT_FOLDER, 'translator', f'chkp_{epoch}')) 
        #torch.save(adv_model.state_dict(), os.path.join(OUTPUT_FOLDER, 'adv', f'chkp_{epoch}.pth'))
        #the_model = TheModelClass(*args, **kwargs)
        #the_model.load_state_dict(torch.load(PATH))
        eval_metrics = test_classification(adv_model, translator_model, eval_dataloader, device)
        print(f"Epoch {epoch} | Acc (adv) = {eval_metrics['adv_accuracy']:.4f} | Loss (trans) = {eval_metrics['translator_loss']:.4f}")
    translator_model.save_pretrained(os.path.join(OUTPUT_FOLDER, 'translator', 'final_model')) 


def analyse_back_trans(args: dict, eval_dataloader):
    OUTPUT_FOLDER = get_output_folder(args)
    translator_model = BartForConditionalGeneration.from_pretrained(os.path.join(OUTPUT_FOLDER, 'translator', f'final_model'))
    tokenizer = AutoTokenizer.from_pretrained("facebook/bart-base")

    # Back-translating sentences.
    en_texts = tokenizer.batch_decode(eval_dataloader.dataset['english_ids'], skip_special_tokens=True)
    device = torch.device(args['device']) if torch.cuda.is_available() else torch.device("cpu")
    pipe = pipeline(task='text2text-generation', model=translator_model, tokenizer=tokenizer, device=device)
    results_trans_en = pipe(en_texts)
    results_trans_en = [r['generated_text'] for r in results_trans_en]

    EVAL_FOLDER = os.path.join(OUTPUT_FOLDER, 'translator', 'evaluation')
    os.makedirs(EVAL_FOLDER, exist_ok=True)
    pd.DataFrame.from_dict({'source_en': eval_dataloader.dataset['source_en'], 'trans_en':results_trans_en}).to_csv(os.path.join(EVAL_FOLDER, f"{args['dataset']}_eval_backtrans.csv"), index=False)
    metrics = utils.compare_sentences(eval_dataloader.dataset['source_en'], results_trans_en)
    with open(os.path.join(EVAL_FOLDER, f"{args['dataset']}_metrics.json"), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)
    return metrics


if __name__ == '__main__':
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)

    DATASET_FOLDER = os.path.join(args['project_folder'], 'datasets', args['dataset'])
    tokenizer = AutoTokenizer.from_pretrained('facebook/bart-base')
    tokenized_train, tokenized_eval = load_tokenised_dataset(args, DATASET_FOLDER, tokenizer)
    
    train_dataloader = DataLoader(tokenized_train, shuffle=True, batch_size=args['batch_size'])
    eval_dataloader = DataLoader(tokenized_eval, batch_size=args['batch_size'])
    OUTPUT_FOLDER = get_output_folder(args)
    if not os.path.exists(os.path.join(OUTPUT_FOLDER, 'translator', f'final_model')):
        train_loop(args, train_dataloader, eval_dataloader)
    if args['debug'] == 0:
        print("Analysing back trans texts from eval set...")
        metrics = analyse_back_trans(args, eval_dataloader)
        pprint(metrics)
