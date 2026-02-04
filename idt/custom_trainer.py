import json
import random
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'  # os.environ["TRANSFORMERS_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] ="1"
import shutil
from typing import List
from glob import glob

import numpy as np
import torch
from pandas import DataFrame
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import matthews_corrcoef
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from transformers import TrainingArguments, Trainer, DataCollatorWithPadding
from transformers import EarlyStoppingCallback, IntervalStrategy
from datasets import Dataset

from utils import get_columns_by_dataset, get_output_folder, get_output_folder_shadow, make_deterministic


np.random.seed(42)
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}


def train_transformer(target_data_train: DataFrame,
                      target_data_eval: DataFrame,
                      args: dict,
                      is_victim: bool=True) -> List[str]:
    columns = get_columns_by_dataset(args['dataset'], args['flip_privacy_utility'])
    def tokenize_function(examples):
        return tokenizer(examples[columns['text']], padding='max_length', max_length=512, truncation=True)

    models_dirs = []
    for task in "privacy", "utility":
        make_deterministic()
        print(f"TASK {task}")
        num_labels = target_data_train[columns[task]].unique().shape[0]
        
        if is_victim:
            tokenizer = AutoTokenizer.from_pretrained(args['model_name'], device=torch.device(args['device']))
            model = AutoModelForSequenceClassification.from_pretrained(args['model_name'], num_labels=num_labels).to(torch.device(args['device']))
            model_dir = os.path.join(get_output_folder(args), f"target", task)
            if 'gpt' in args['model_name']:
                tokenizer.pad_token = tokenizer.eos_token
                model.config.pad_token_id = model.config.eos_token_id
        else:
            tokenizer = AutoTokenizer.from_pretrained(args['shadow_type'], device=torch.device(args['device']))
            model = AutoModelForSequenceClassification.from_pretrained(args['shadow_type'], num_labels=num_labels).to(torch.device(args['device']))
            model_dir = os.path.join(get_output_folder_shadow(args), task)
            if 'gpt' in args['shadow_type']:
                tokenizer.pad_token = tokenizer.eos_token
                model.config.pad_token_id = model.config.eos_token_id
        train_dataset = Dataset.from_pandas(target_data_train.copy())
        eval_dataset = Dataset.from_pandas(target_data_eval.copy())
        tokenized_train = train_dataset.map(tokenize_function, batched=True).rename_column(columns[task], "labels")
        tokenized_eval = eval_dataset.map(tokenize_function, batched=True).rename_column(columns[task], "labels")

        models_dirs.append(model_dir)
        if os.path.exists(model_dir):
            print(f'Model already trained: {model_dir}')
            continue
        training_args = TrainingArguments(
            per_device_train_batch_size=args['batch_size'],
            fp16=True,
            fp16_opt_level='O1',
            output_dir=model_dir,
            num_train_epochs=args['epochs'],
            learning_rate=args['lr'],
            lr_scheduler_type="linear",
            warmup_ratio=0.1,
            evaluation_strategy = IntervalStrategy.EPOCH,
            save_strategy = IntervalStrategy.EPOCH,
            load_best_model_at_end=True,
            greater_is_better=False,
            metric_for_best_model='eval_loss'
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer, padding=True, max_length=512),
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            compute_metrics=compute_metrics,
            callbacks = [EarlyStoppingCallback(early_stopping_patience=3)]
        )
        trainer.train()
        trainer.save_model()

        with open(f"{model_dir}/log.log", 'w') as output:
            for row in trainer.state.log_history:
                output.write(str(row) + '\n')
        with open(f"{model_dir}/args.json", 'w') as f:
            f.write(json.dumps(args, indent=4, sort_keys=True))

        checkpoints = glob(os.path.join(args['project_folder'], model_dir, "checkpoint-*"))
        [shutil.rmtree(c, ignore_errors=True) for c in checkpoints]
    return models_dirs


def save_report(args: dict, df_test_results: DataFrame, model_type: str='target'):
    for task in "privacy", "utility":
        y_true = df_test_results[f"y_true_{task}"].to_list()
        y_pred = df_test_results[f"y_pred_{task}"].to_list()
        report = classification_report(y_true, y_pred, output_dict=True)
        mcc = matthews_corrcoef(y_true, y_pred)
        report['mcc'] = mcc
        report_path = os.path.join(get_output_folder(args), model_type, task, f"classification_report_original.json")
        print(f"Task: {task} | Test accuracy = {report['accuracy']*100:.2f}% | Test MCC = {mcc:.4f}")
        with open(report_path, 'w') as f:
            f.write(json.dumps(report, indent=4, sort_keys=True))


def _run_inference_target(texts: List[str], args: dict, results_dict: dict) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(args['model_name'], device=torch.device(args['device']))
    if 'gpt' in args['model_name']:
        tokenizer.pad_token = tokenizer.eos_token
    for task in "privacy", "utility":
        print(f"Task {task}")
        model_path = os.path.join(get_output_folder(args), "target", task)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, max_length=512, truncation=True)
        results = nlp(texts)
        y_pred = np.array([int(r['label'].replace("LABEL_", "")) for r in results])
        results_dict[f"y_pred_{task}"] = y_pred
    return results_dict


def test_target_model(args: dict, df_test: DataFrame) -> DataFrame:
    results_dict = {"y_true_utility":[], "y_pred_utility":[], 
                    "y_true_privacy":[], "y_pred_privacy":[],
                    "text":[]}
    columns = get_columns_by_dataset(args['dataset'], args['flip_privacy_utility'])
    texts = df_test[columns['text']].to_list()
    results_dict = _run_inference_target(texts, args, results_dict)
    results_dict[f"text"] = texts
    results_dict[f"y_true_privacy"] = np.array(df_test[columns["privacy"]].to_list())
    results_dict[f"y_true_utility"] = np.array(df_test[columns["utility"]].to_list())
    df_test_results = DataFrame.from_dict(results_dict)
    return df_test_results
