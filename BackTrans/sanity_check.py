import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'
import argparse
import random
from pprint import pprint

import torch
import numpy as np
from evaluate import load
from sklearn.model_selection import train_test_split
from transformers import pipeline


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--project_folder", type=str, default="/home/pedro/Projects/PrivacyAttack/BackTrans")
    return parser


def load_europarl(project_folder: str, debug=0):
    """It loads the FR and EN Europarl dataset and splits it into
    train/test sets, with splits 90:10.
    """
    french_path = os.path.join(project_folder, 'fr-en', 'europarl-v7.fr-en.fr')
    english_path = os.path.join(project_folder, 'fr-en', 'europarl-v7.fr-en.en')
    with open(french_path, 'r', encoding='utf8') as f:
        fr = f.readlines()
        fr = [i.lower().rstrip() for i in fr]
    with open(english_path, 'r', encoding='utf8') as f:
        en = f.readlines()
        en = [i.lower().rstrip() for i in en]
    pairs = list(zip(en, fr))
    if debug == 1:
        pairs = pairs[0:100]
    train, test = train_test_split(pairs, test_size=.1, random_state=42)
    en_train, fr_train = zip(*train)
    en_test, fr_test = zip(*test)
    return list(en_train), list(fr_train), list(en_test), list(fr_test)


def compute_metrics(references, predictions):
    bleu_scorer = load("bleu")
    rouge_scorer = load("rouge")
    bleuscore = bleu_scorer.compute(predictions=predictions, references=[[s] for s in references])['bleu']
    rougeresults = rouge_scorer.compute(predictions=predictions, references=references, rouge_types=['rouge1', 'rouge2','rougeL'])
    rouge1 = rougeresults["rouge1"]
    rouge2 = rougeresults["rouge2"]
    rougeL = rougeresults["rougeL"]
    return {"bleu": bleuscore, "rouge1": rouge1, "rouge2": rouge2, "rougeL": rougeL}


if __name__ == '__main__':
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)

    en_train, fr_train, en_test, fr_test = load_europarl(args['project_folder'], args['debug'])

    pipe = pipeline(task='translation_en_to_fr', model='Helsinki-NLP/opus-mt-en-fr')
    results_en_fr = pipe(en_test, src_lang='en', tgt_lang='fr')
    results_en_fr = [r['translation_text'] for r in results_en_fr]
    metrics_en_fr = compute_metrics(fr_test, results_en_fr)
    print('metrics_en_fr', metrics_en_fr)

    pipe = pipeline(task='translation_fr_to_en', model='Helsinki-NLP/opus-mt-fr-en', max_length=512)
    results_fr_en = pipe(fr_test, src_lang='fr', tgt_lang='en')
    results_fr_en = [r['translation_text'] for r in results_fr_en]
    metrics_fr_en = compute_metrics(en_test, results_fr_en)
    print('metrics_fr_en', metrics_fr_en)
    print(results_fr_en)
