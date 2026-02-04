import os
import argparse
from pprint import pprint
from typing import Dict, List

import pandas as pd
from transformers import pipeline, AutoTokenizer

import utils


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default='cuda:0')
    parser.add_argument("--dataset", type=str, default='shakespeare')
    parser.add_argument("--project_folder", type=str, default="/mnt/sdd/PrivacyAttack/BackTrans")
    return parser


def translate_en2fr(en_texts: List[str], device='cpu') -> List[str]:
    """It uses a zero-shot model to translate English texts to French.
    It truncates text to 512 tokens.
    """
    tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr", device=device)
    input_ids_truncated = tokenizer(en_texts, truncation=True, max_length=512)
    en_texts = tokenizer.batch_decode(input_ids_truncated['input_ids'], skip_special_tokens=True)
    
    pipe = pipeline(task='translation_en_to_fr', model='Helsinki-NLP/opus-mt-en-fr', tokenizer=tokenizer, device=device)
    results_en_fr = pipe(en_texts, src_lang='en', tgt_lang='fr')
    results_en_fr = [r['translation_text'] for r in results_en_fr]
    return results_en_fr


def translate_fr2en(en_texts: List[str], device='cpu') -> List[str]:
    """It uses a zero-shot model to translate French texts to English.
    It truncates text to 512 tokens.
    """
    tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en", device=device)
    input_ids_truncated = tokenizer(en_texts, truncation=True, max_length=512)
    en_texts = tokenizer.batch_decode(input_ids_truncated['input_ids'], skip_special_tokens=True)
    
    pipe = pipeline(task='translation_fr_to_en', model='Helsinki-NLP/opus-mt-fr-en', tokenizer=tokenizer, device=device)
    results_en_fr = pipe(en_texts, src_lang='fr', tgt_lang='en')
    results_en_fr = [r['translation_text'] for r in results_en_fr]
    return results_en_fr


if __name__ == '__main__':
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)

    DATASET_FOLDER = os.path.join(args['project_folder'], 'datasets', args['dataset'])
    attacker_eval_path = os.path.join(DATASET_FOLDER, 'attacker_eval.csv')
    attacker_train_path = os.path.join(DATASET_FOLDER, 'attacker_train.csv')
    test_path = os.path.join(DATASET_FOLDER, 'target_test.csv')
    attacker_eval = pd.read_csv(attacker_eval_path)
    attacker_train = pd.read_csv(attacker_train_path)
    test_df = pd.read_csv(test_path)
    
    colum_name = utils.get_columns_by_dataset(args['dataset'])['text']
    attacker_eval[f'{colum_name}_fr'] = translate_en2fr(attacker_eval[colum_name].to_list(), args['device'])
    attacker_eval[f'{colum_name}_en'] = translate_fr2en(attacker_eval[f'{colum_name}_fr'].to_list(), args['device'])
    attacker_eval.to_csv(attacker_eval_path, index=False)
    print('Done eval')
    attacker_train[f'{colum_name}_fr'] = translate_en2fr(attacker_train[colum_name].to_list(), args['device'])
    attacker_train[f'{colum_name}_en'] = translate_fr2en(attacker_train[f'{colum_name}_fr'].to_list(), args['device'])
    attacker_train.to_csv(attacker_train_path, index=False)
    print('Done train')
    test_df[f'{colum_name}_fr'] = translate_en2fr(test_df[colum_name].to_list(), args['device'])
    test_df[f'{colum_name}_en'] = translate_fr2en(test_df[f'{colum_name}_fr'].to_list(), args['device'])
    test_df.to_csv(test_path, index=False)
    print('done')
