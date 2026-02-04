import argparse
import json
import random
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'  # os.environ["TRANSFORMERS_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] ="1"
os.environ['TOKENIZERS_PARALLELISM']='true'
import contextlib
import joblib
from ast import literal_eval
from tqdm import tqdm
from typing import Any, Union, Tuple, Dict, List, Callable, Set
from pprint import pprint

import numpy as np
import pandas as pd
import nltk
import torch
from transformers import AutoModelForSequenceClassification
from pandas import DataFrame
from torchtext.vocab.vectors import GloVe

from custom_trainer import train_transformer, test_target_model, _run_inference_target, save_report
from utils import get_columns_by_dataset, get_output_folder, get_output_folder_shadow, load_data, make_deterministic
import shadows_captum as shadows_captum


def get_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--allow_verb_noun_swap", type=int, default=0)
    parser.add_argument("--dataset", type=str, default="app_reviews", help="app_reviews")
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--do_attackers", type=int, default=1)
    parser.add_argument("--do_victims", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--experiment_name", type=str, default="debug")
    parser.add_argument("--flip_privacy_utility", type=int, default=0)
    parser.add_argument("--glove_dim", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--model_name", type=str, default="prajjwal1/bert-tiny", help='distilroberta-base')
    parser.add_argument("--n_candidates_per_token", type=int, default=200)
    parser.add_argument("--n_candidates_per_sentence", type=int, default=30)
    parser.add_argument("--n_words_priv", type=lambda x: int(x) if x.isdigit() else float(x), default=.25)
    parser.add_argument("--n_words_util", type=lambda x: int(x) if x.isdigit() else float(x), default=2)
    parser.add_argument("--project_folder", type=str, default="/home/pedro/Projects/PrivacyAttack/privacy_attack")
    parser.add_argument("--shadows", type=int, default=1, help='number of shadow models.')
    parser.add_argument("--shadow_type", type=str, default="prajjwal1/bert-tiny", help='distilroberta-base')
    return parser                                                                                     


#####################################################################


@contextlib.contextmanager
def tqdm_joblib(tqdm_object):  # https://stackoverflow.com/questions/24983493/tracking-progress-of-joblib-parallel-execution
    """Context manager to patch joblib to report into tqdm progress bar given as argument"""
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)
    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


class Adversarial():
    def __init__(self):
        self.text, self.privacy_label, self.utility_label, self.adversarial_text = [],[],[],[]
        self.privacy_pred, self.utility_pred = [], []
    def add(self, review, priv_label, util_label, adv, pred_priv, pred_util):
        self.text.append(review)
        self.privacy_label.append(priv_label)
        self.utility_label.append(util_label)
        self.adversarial_text.append(adv)
        self.privacy_pred.append(pred_priv)
        self.utility_pred.append(pred_util)
    def keep_these_texts(self, texts: List[str]):
        df = DataFrame.from_dict({"text": self.text, "adversarial_text": self.adversarial_text,
                                  "utility_label": self.utility_label, "privacy_label": self.privacy_label,
                                  "privacy_pred":self.privacy_pred,"utility_pred":self.utility_pred})
        df = df[df['text'].isin(texts)]
        self.text = df.text.to_list()
        self.adversarial_text = df.adversarial_text.to_list()
        self.utility_label = df.utility_label.to_list()
        self.privacy_label = df.privacy_label.to_list()
    def __len__(self):
        return len(self.text)
    def to_dict(self):
        return {'privacy_label': self.privacy_label, "privacy_pred":self.privacy_pred,
                'utility_label':self.utility_label, "utility_pred":self.utility_pred,
                'adversarial_text': self.adversarial_text, 'text': self.text,                
                'idx': [i for i in range(len(self.text))]}
    def to_pandas(self):
        return DataFrame.from_dict(self.to_dict())


def _extract_words_from_tuples(explanation: List[Tuple[str, float]], n_words: Union[int, float]=11) -> List[str]:
    """It receives tuples with words and their scores.
    This function returns the words with the highest scores.

    explanation : List of (str, float).
    n_words : if int  >0, the top n_words will be retrieved.
              If float, it is the proportion of words in the sentence.
              if int <=0, positive words will be retrieved.

    Returns: the words with the highest scores.
    """
    if isinstance(explanation, str):
        explanation = literal_eval(explanation)
    if isinstance(n_words, int):
        n_words = min(n_words, len(explanation))
    else:
        n_words = max(1, int(n_words * len(explanation)))
    explanation = sorted(explanation, key=lambda x: x[1], reverse=True)
    if n_words <= 0:
        words = [x[0] for x in explanation if x[1] > 0]
        if len(words) == 0:
            words = [x[0] for x in explanation if x[1] < 0]
        return words
    return list(list(zip(*explanation))[0])[0:n_words]


def _search_candidate_words(W: List[str], glove_vec: GloVe, n_candidates_per_token:int=5) -> Dict[str, List[str]]:
    def _indices2words(indices: list) -> List[str]:
        return [glove_vec.itos[i] for i in indices]
    words = glove_vec.get_vecs_by_tokens(W, lower_case_backup=True)
    # From every word in W to every Glove vector.
    dists = -torch.cdist(glove_vec.vectors, words, p=2).cpu().detach().T
    return {w: _indices2words(dists[i].topk(n_candidates_per_token)[1]) for (i, w) in enumerate(W)}  # topk tuple: 0: values, 1: indices


def get_final_candidates(args: dict,
                         explanation_priv: List[Tuple[str, float]],
                         explanation_util: List[Tuple[str, float]],
                         glove_vec) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    top_words_priv = _extract_words_from_tuples(explanation_priv, n_words=args['n_words_priv'])
    candidates_priv = _search_candidate_words(top_words_priv, glove_vec, n_candidates_per_token=args['n_candidates_per_token'])

    top_words_util = _extract_words_from_tuples(explanation_util, n_words=args['n_words_util'])
    candidates_util = _search_candidate_words(top_words_util, glove_vec, n_candidates_per_token=args['n_candidates_per_token'])

    if args['ablation']:  # Ignoring utility.
        useful_keys = [key for key in candidates_priv.keys()]
    else:
        useful_keys = [key for key in candidates_priv.keys() if key not in candidates_util.keys()]
    final_candidates = {key: candidates_priv[key] for key in useful_keys}
    return candidates_priv, candidates_util, final_candidates


def pos_tags_match(sentence1: str, sentence2: str, allow_verb_noun_swap: bool=False) -> bool:
    """TextAttack also uses by default NLTK universal tagset.

    allow_verb_noun_swap (bool, False): If `True`, allow verbs to be swapped with nouns and vice versa.
        We set the default to False, but TextAttack's TextFooler uses True.
    """
    tags1 = nltk.pos_tag(nltk.word_tokenize(sentence1), tagset='universal')
    tags2 = nltk.pos_tag(nltk.word_tokenize(sentence2), tagset='universal')
    if len(tags1) != len(tags2):
        return False
    for i in range(len(tags1)):
        if tags1[i][1] != tags2[i][1]:
            if allow_verb_noun_swap and ((tags1[i][1]=='VERB' and tags2[i][1]=='NOUN') or (tags1[i][1]=='NOUN' and tags2[i][1]=='VERB')):
                continue
            return False
    return True


def generate_adv(example_sentence: str,
                 final_candidates: Dict[str, List[str]],
                 n_candidates_per_sentence: int,
                 allow_verb_noun_swap: int=False) -> List[str]:
    """ It returns a list of potential adversarial sentences to deceive the
    shadows. Sentences' tokens and example_sentence match their POS-Tag.
    """
    adv_already_tried = set()
    for n_words_to_change in range(len(final_candidates.keys())):
        for attempt in range(70):
            words_to_change = random.sample(list(final_candidates.keys()), (n_words_to_change+1))
            adv_sentence = example_sentence
            for token in words_to_change:
                candidate = random.choice(final_candidates[token])
                temp = adv_sentence.replace(token, candidate)
                if pos_tags_match(temp, example_sentence, allow_verb_noun_swap):
                    adv_sentence = temp
            if adv_sentence in adv_already_tried:
                continue
            adv_already_tried.add(adv_sentence)
            if n_candidates_per_sentence > 0 and len(adv_already_tried) == n_candidates_per_sentence:
                return list(adv_already_tried)
    return list(adv_already_tried)


def attack_sentences(example_sentences: List[str],
                     true_privacy_labels: List[int],
                     true_utility_labels: List[int],
                     candidates_priv: List[Dict[str, List[str]]],
                     final_candidates: List[Dict[str, List[str]]],
                     predict_privacy: Callable,
                     predict_utility: Callable,
                     n_candidates_per_sentence: int,
                     allow_verb_noun_swap: int=False,
                     ablation=False) -> List[Tuple[str, int, int, str, int, int]]:
    assert len(example_sentences) == len(final_candidates)
    assert len(example_sentences) == len(true_privacy_labels)
    assert len(true_privacy_labels) == len(true_utility_labels)
    pred_dict = {'adv_sentence':[], 'original_idx': [], 'original_sentence': [],
                 'true_priv': [], 'true_util': [],
                 'priv_pred':[], 'util_pred':[],'priv_score':[], 'util_score':[]}
    def process_example(i: int, example_sentence: str) -> List[str]:
        candidates = final_candidates[i]
        if len(candidates) == 0:
            print("PROBLEM!, no candidates for: ", example_sentence)
            return []
        potential_adv_sentences = generate_adv(example_sentence, candidates, n_candidates_per_sentence, allow_verb_noun_swap)
        return potential_adv_sentences

    with tqdm_joblib(tqdm(desc="Generating adversarial sentences", total=len(example_sentences))) as progress_bar:
        results = joblib.Parallel(n_jobs=11)(joblib.delayed(process_example)(i, example_sentence) for i, example_sentence in enumerate(example_sentences))
    for i, potential_adv_sentences in enumerate(results):
        if len(potential_adv_sentences) > 0:
            pred_dict['adv_sentence'].extend(potential_adv_sentences)
            pred_dict['original_sentence'].extend([example_sentences[i] for _ in potential_adv_sentences])
            pred_dict['original_idx'].extend([i for _ in potential_adv_sentences])
            pred_dict['true_priv'].extend([true_privacy_labels[i] for _ in potential_adv_sentences])
            pred_dict['true_util'].extend([true_utility_labels[i] for _ in potential_adv_sentences])
    priv_pred_score = predict_privacy(pred_dict['adv_sentence'])  # [(int, float)]
    util_pred_score = predict_utility(pred_dict['adv_sentence'])
    pred_dict['priv_pred'] = [i[0] for i in priv_pred_score]
    pred_dict['util_pred'] = [i[0] for i in util_pred_score]
    pred_dict['priv_score'] = [i[1] for i in priv_pred_score]
    pred_dict['util_score'] = [i[1] for i in util_pred_score]
    pred_df = DataFrame.from_dict(pred_dict)
    if ablation:  # Ignoring utility.
        pred_df = pred_df[(pred_df['priv_pred']!=pred_df['true_priv'])]
    else:
        pred_df = pred_df[(pred_df['priv_pred']!=pred_df['true_priv']) &
                          (pred_df['util_pred']==pred_df['true_util'])]
    # Picking the strongest candidate for each example_sentence:
    pred_df = pred_df.sort_values('priv_score', ascending=False).drop_duplicates(['original_idx'])
    adv_predictions = []
    for i, row in pred_df.iterrows():
        adv_predictions.append([row['original_sentence'], row['true_priv'], row['true_util'],
                                row['adv_sentence'], row['priv_pred'], row['util_pred']])
    return adv_predictions


#####################################################################
def attack_victims(adversarial: Adversarial, args: dict) -> DataFrame:
    results_dict = {"y_true_utility":[], "y_pred_utility":[],
                    "y_true_privacy":[], "y_pred_privacy":[],
                    "adversarial_text":[], "original_text":[]}
    results_dict = _run_inference_target(adversarial.adversarial_text, args, results_dict)
    results_dict[f"y_true_privacy"] = np.array(getattr(adversarial, f"privacy_label"))
    results_dict[f"y_true_utility"] = np.array(getattr(adversarial, f"utility_label"))
    results_dict[f"adversarial_text"] = adversarial.adversarial_text
    results_dict[f"original_text"] = adversarial.text
    return DataFrame.from_dict(results_dict)[["y_true_utility", "y_pred_utility", "y_true_privacy", "y_pred_privacy", "adversarial_text", "original_text"]]


def do_attackers(args: dict,
                 attacker_data_train: DataFrame,
                 attacker_data_eval: DataFrame,
                 target_data_test: DataFrame) -> Adversarial:
    """(i) Loads attackers,
    (ii) run unseen sentences through attackers,
    (iii) and from the correctly classified sentences, generate adversarial ones.
    """
    target_data_test = target_data_test.copy()
    priv_path, util_path = train_transformer(attacker_data_train, attacker_data_eval, args, is_victim=False)
    priv_model = AutoModelForSequenceClassification.from_pretrained(priv_path)
    util_model = AutoModelForSequenceClassification.from_pretrained(util_path)
    test_size = target_data_test.shape[0]
    columns = get_columns_by_dataset(args['dataset'], args['flip_privacy_utility'])

    explanations_path = os.path.join(get_output_folder_shadow(args), "explanations.csv")
    if not os.path.exists(explanations_path):
        explanations_priv = shadows_captum.run_through(priv_model, args['shadow_type'],
                                                    target_data_test[columns['text']].to_list(),
                                                    target_data_test[columns['privacy']].to_list())
        explanations_util = shadows_captum.run_through(util_model, args['shadow_type'],
                                                    target_data_test[columns['text']].to_list(),
                                                    target_data_test[columns['utility']].to_list())
        target_data_test['pred_priv'] = explanations_priv.y_pred
        target_data_test['pred_util'] = explanations_util.y_pred
        dict_test_results = {'y_true_privacy':target_data_test[columns['privacy']].to_list(), 'y_true_utility':target_data_test[columns['utility']].to_list(),
                            'y_pred_privacy':target_data_test['pred_priv'], 'y_pred_utility':target_data_test['pred_util']}
        save_report(args, DataFrame.from_dict(dict_test_results), f"attacker_{args['shadow_type'].replace('/', '_')}")
        target_data_test = target_data_test[(target_data_test["pred_priv"] == target_data_test[columns['privacy']]) & 
                                            (target_data_test["pred_util"] == target_data_test[columns['utility']])]
        print(f"Attacker accuracy on original sentences for both tasks: {target_data_test.shape[0]}/{test_size} = {target_data_test.shape[0] / test_size}")
    
        explanations = explanations_priv.to_pandas().merge(explanations_util.to_pandas(), on='idx', suffixes=('_priv', '_util'))
        explanations = explanations[(~explanations['token2score_priv'].isnull()) & (~explanations['token2score_util'].isnull())]
        explanations.to_csv(explanations_path, index=False)
    else:
        explanations = pd.read_csv(explanations_path)

    glove_vec = GloVe(name='6B', dim=args['glove_dim'], cache=os.path.join(args['project_folder'], '.vector_cache'))
    parallel = joblib.Parallel(n_jobs=11, timeout=99999)
    with tqdm_joblib(tqdm(desc="Getting useful candidates", total=len(explanations))) as progress_bar:
        p_u_f = parallel(joblib.delayed(get_final_candidates)(args, row['token2score_priv'], row['token2score_util'], glove_vec) for (i, row) in explanations.iterrows())
    candidates_priv, candidates_util, final_candidates = zip(*p_u_f)

    predictor_priv = shadows_captum.build_predictor_pipeline(priv_model, args['shadow_type'], args['device'])
    predictor_util = shadows_captum.build_predictor_pipeline(util_model, args['shadow_type'], args['device'])
    make_deterministic()
    advs = attack_sentences(explanations['texts_priv'].to_list(),
                            explanations['y_true_priv'].to_list(), explanations['y_true_util'].to_list(),
                            candidates_priv, final_candidates,
                            predictor_priv, predictor_util,
                            args['n_candidates_per_sentence'],
                            args['allow_verb_noun_swap'],
                            ablation=args['ablation'])

    adversarial = Adversarial()
    [adversarial.add(*adv) for adv in advs]
    print(f"{len(adversarial)} candidates from {len(explanations)} sentences")
    adversarial.to_pandas().to_csv(os.path.join(get_output_folder_shadow(args), f"atck_{args['shadows']}", "adversarial_which_deceived_shadow.csv"), index=False)
    return adversarial


def save_attack_metrics(df: DataFrame, args: dict) -> dict:
    summary_filepath = os.path.join(get_output_folder_shadow(args), f"atck_{args['shadows']}", f"summary_attack.json")
    attack_success = df[(df["y_pred_privacy"] != df["y_true_privacy"]) &
                        (df["y_pred_utility"] == df["y_true_utility"])].shape[0]
    success_privacy = df[df["y_pred_privacy"] != df["y_true_privacy"]].shape[0]
    success_utility = df[df["y_pred_utility"] == df["y_true_utility"]].shape[0]
    total_rows = df.shape[0]
    summary_dict = {"attack_success": attack_success / total_rows,
                    "success_privacy": success_privacy / total_rows,
                    "success_utility": success_utility / total_rows,
                    "attack_success (raw)": attack_success,
                    "success_privacy (raw)": success_privacy,
                    "success_utility (raw)": success_utility,
                    "Total number of sentences": total_rows}
    with open(summary_filepath, 'w') as f:
        f.write(json.dumps(summary_dict, indent=4, sort_keys=True))
    return summary_dict


if __name__ == "__main__":
    make_deterministic()
    parser = get_parser()
    args = vars(parser.parse_args())
    pprint(args)
    output_folder = get_output_folder(args)
    os.makedirs(output_folder, exist_ok=True)
    shadows_folder = get_output_folder_shadow(args)
    os.makedirs(shadows_folder, exist_ok=True)
    shadows_attack_folder = os.path.join(shadows_folder, f"atck_{args['shadows']}")
    os.makedirs(shadows_attack_folder, exist_ok=True)
    with open(f"{shadows_attack_folder}/args.json", 'w') as f:
        f.write(json.dumps(args, indent=4, sort_keys=True))

    target_data_train, target_data_eval, target_data_test, attacker_data_train, attacker_data_eval = \
        load_data(args["project_folder"], args['dataset'], args['debug'])
    print(f"Len target_data_train: {len(target_data_train)}")
    print(f"Len target_data_eval: {len(target_data_eval)}")
    print(f"Len target_data_test: {len(target_data_test)}")
    print(f"Len attacker_data_train: {len(attacker_data_train)}")
    print(f"Len attacker_data_eval: {len(attacker_data_eval)}")

    adversarial = None
    if args['do_attackers']:
        adversarial = do_attackers(args, attacker_data_train, attacker_data_eval, target_data_test)
        print("Attackers loaded!")

    if args['do_victims']:
        model_dir = os.path.join(output_folder, "target")
        if not os.path.exists(f"{model_dir}/privacy") or not os.path.exists(f"{model_dir}/utility"):
            train_transformer(target_data_train, target_data_eval, args, is_victim=True)

        df_test_results_path = os.path.join(get_output_folder(args), "target", f"df_original_predictions.csv")
        if not os.path.exists(df_test_results_path):
            df_test_results = test_target_model(args, target_data_test)
            df_test_results.to_csv(df_test_results_path, index=False)
            save_report(args, df_test_results, "target")
        else:
            df_test_results = pd.read_csv(df_test_results_path)

        TPs = df_test_results[(df_test_results["y_pred_utility"]==df_test_results["y_true_utility"]) &
                              (df_test_results["y_pred_privacy"]==df_test_results["y_true_privacy"])].copy()
        tps_rate = TPs.shape[0] / df_test_results.shape[0]
        print(f"True positives only: {TPs.shape[0]}/{df_test_results.shape[0]} = {tps_rate:.4f}")

        if adversarial is not None:            
            adversarial.keep_these_texts(TPs['text'])
            print("len(adversarial.text) left:", len(adversarial.text))
            df = attack_victims(adversarial, args)
            success = df[(df["y_true_utility"]==df["y_pred_utility"])&(df["y_true_privacy"]!=df["y_pred_privacy"])].copy()
            print(f"Attack success: {success.shape[0]} / {df.shape[0]}")
            attack_path = os.path.join(shadows_folder, f"atck_{args['shadows']}", f"attacked_sentences.csv")
            df.to_csv(attack_path, index=False)
            save_attack_metrics(df, args)
