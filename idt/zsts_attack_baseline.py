import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8'
import argparse
import random
import json
import time
import contextlib
import joblib
from tqdm import tqdm
from pprint import pprint

import torch
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BertTokenizer, BertForMaskedLM
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

import sentence_quality_utils as su


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.use_deterministic_algorithms(True)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="trustpilot_location")
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--experiment_name", type=str, default="0")
    parser.add_argument("--model_name_target", type=str, default="distilroberta-base")
    parser.add_argument("--project_folder", type=str, default="/mnt/sdd/PrivacyAttack/privacy_attack")

    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--s", type=int, default=2)
    parser.add_argument("--p", type=float, default=1e-1)

    parser.add_argument("--run_sentence_metrics", type=int, default=0)
    return parser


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


def get_output_folder(args: dict) -> str:
    return os.path.join(args['project_folder'],
                        "experiments",
                        args['dataset'],
                        args['experiment_name'])


class ZSTS():

    def __init__(self):
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.model = BertForMaskedLM.from_pretrained("bert-base-uncased", output_hidden_states=True)
        self.subs_table = {}
        self.embeddings = self.model.base_model.embeddings.word_embeddings.weight.cpu().detach().numpy()

    def get_token_probabilities(self, text, n=10):
        """
        This function takes a string as input and returns:
        (i) a list of tuples with the probability of each token in the string.
        (ii) a list of tuples with the probability of the n most likely tokens for each token in the string.
        """
        text = text.lower()
        input_ids = self.tokenizer.encode_plus(text, return_tensors="pt", max_length=512, truncation=True)["input_ids"]
        tokens_probs, tokens_tops = [], {}
        for i in range(len(input_ids[0])):
            # Create a masked input by replacing the current word with [MASK] token
            masked_input = input_ids.clone()
            masked_input[0][i] = self.tokenizer.mask_token_id

            with torch.no_grad():
                output = self.model(input_ids=masked_input)
                logits = output.logits[0][i]

            probs = F.softmax(logits, dim=-1).cpu().numpy()
            tokens_probs.append((self.tokenizer.decode([input_ids[0][i].item()]), probs[input_ids[0][i].item()]))
            
            top_n_indices = np.argsort(probs)[-n:]
            top_n_probs = probs[top_n_indices]
            top_n_words = [self.tokenizer.decode([idx.item()]) for idx in top_n_indices]
            tokens_tops[self.tokenizer.decode([input_ids[0][i].item()])] = list(zip(top_n_words, top_n_probs))
        return tokens_probs, tokens_tops

    def get_word_probabilities(self, tokens_probs):
        """In the case that
            a word is composed of multiple sub-word tokens,
            the final probability of the multi-token word is
            the product of the probabilities of its constituent tokens.
        """
        word_probs = []
        last_word, last_prob = "", 1.0
        for word, probs in reversed(tokens_probs):
            if word.startswith('##'):
                last_prob *= probs
                last_word = word.replace('##', '') + last_word
            else:
                if last_word != "":
                    last_prob *= probs
                    last_word = word.replace('##', '') + last_word
                    word_probs.append((last_word, last_prob))
                    last_word, last_prob = "", 1.0
                else:
                    word_probs.append((word, probs))
        return list(reversed(word_probs))

    def _get_bert_embeddings(self, token: str) -> np.ndarray:
        """Tokenizes the token string and returns
        its vocab embeddings.
        """
        word_ipt_ids = self.tokenizer.encode_plus(token, add_special_tokens=False, max_length=512, truncation=True, return_tensors="pt")["input_ids"]
        if word_ipt_ids.shape[1] > 1:
            return self.embeddings[word_ipt_ids].mean(axis=1)  # Shape: (1, 768)
        return self.embeddings[word_ipt_ids].reshape(1, -1)  # Shape: (1, 768)

    def _change_word(self, word: str, tokens_tops: dict, k=1, s=2):
        """For numeric tokens, it returns a random number of the same length.
        For non-numeric tokens, it retrieves the most probable tokens from token_tops,
        sort the candidates by cosine similarity over LLM's embeddings, and
        return a candidate from the top k most similar within a radius s.
        If there less than k words within distance s, it returns ''.
        """
        if word.isdigit():
            n = len(word)
            range_start = 10**(n-1)
            range_end = (10**n)-1
            return str(random.randint(range_start, range_end))
        word_ipt_ids = self.tokenizer.encode_plus(word, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        replace = ""
        for token_id in word_ipt_ids:
            token_str = self.tokenizer.decode([token_id.item()])
            if token_str in self.subs_table:
                chosen = self.subs_table[token_str]
                replace += chosen.replace('##', '')
                continue
            candidates = tokens_tops[token_str]
            embedding1 = self._get_bert_embeddings(token_str)
            for i, candidate in enumerate(candidates):
                embedding2 = self._get_bert_embeddings(candidate[0])
                cos_sim = cosine_similarity(embedding1, embedding2).item()
                candidates[i] = (candidate[0], candidate[1], cos_sim)
            #candidates = [i for i in candidates if i[2] <= s]  TODO: what is radius s??
            candidates = [i for i in candidates if i[0] != token_str]  # Excluding itself.
            sorted(candidates, key=lambda x: x[2], reverse=True)
            sorted_by_cossim = candidates[0:k]
            chosen = random.sample(sorted_by_cossim, 1)[0][0]
            self.subs_table[token_str] = chosen
            replace += chosen.replace('##', '')
        return replace

    def substitute_words(self, word_probs, tokens_tops, k, s, p=0.01):
        word_probs = word_probs.copy()
        return_word = ""
        for i, (word, prob) in enumerate(word_probs):
            if word in ["[CLS]", "[SEP]"]:
                continue
            if prob <= p:
                word = self._change_word(word, tokens_tops, k, s)
            return_word = return_word + word + " "
        return return_word
    
    def attack_text(self, text, n=10, k=1, s=2, p=0.01, return_word_probs=False):
        tokens_probs, tokens_tops = self.get_token_probabilities(text, n)
        word_probs = self.get_word_probabilities(tokens_probs)
        w = self.substitute_words(word_probs, tokens_tops, k, s, p)
        if return_word_probs:
            return w, word_probs
        return w


def run_baseline(args: dict) -> pd.DataFrame:
    start = time.time()
    experiment_folder = os.path.join(get_output_folder(args), "zsts_attack")
    os.makedirs(experiment_folder, exist_ok=True)
    target_predictions_path = os.path.join(get_output_folder(args), "target", "df_original_predictions.csv")
    df = pd.read_csv(target_predictions_path)
    print("Test set size:", df.shape[0])
    TPs = df[(df["y_pred_utility"]==df["y_true_utility"]) &
             (df["y_pred_privacy"]==df["y_true_privacy"])].copy()
    print("True positives only:", TPs.shape[0])

    print(f"Attacking!")
    args_json = os.path.join(experiment_folder, "args_zsts.json")
    with open(args_json, 'w') as f:
        f.write(json.dumps(args, indent=4, sort_keys=True))

    zsts = ZSTS()
    def attack_texts_container(zsts, t):
        return zsts.attack_text(t, args['n'], args['k'], args['s'], args['p'], False)
    parallel = joblib.Parallel(n_jobs=4, timeout=99999)
    with tqdm_joblib(tqdm(desc="Generating adv. texts", total=TPs.shape[0])) as progress_bar:
        attacked_texts = parallel(joblib.delayed(attack_texts_container)(zsts, t) for t in TPs["text"].to_list())

    #attacked_texts = [zsts.attack_text(w,
    #                                   n=args['n'],
    #                                   k=args['k'],
    #                                   s=args['s'],
    #                                   p=args['p'],
    #                                   return_word_probs=False) for w in tqdm(TPs["text"].to_list(), desc="Processing")]

    # Querying privacy.
    tokenizer = AutoTokenizer.from_pretrained(args['model_name_target'], device=torch.device(args['device']))
    model_path = os.path.join(get_output_folder(args), "target/privacy")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(torch.device(args['device']))
    nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, device=torch.device(args['device']), max_length=512, truncation=True)
    results = nlp(attacked_texts)
    perturbed_output_privacy = np.array([int(r['label'].replace("LABEL_", "")) for r in results])

    # Querying utility.
    model_path = os.path.join(get_output_folder(args), "target/utility")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(torch.device(args['device']))
    nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, device=torch.device(args['device']), max_length=512, truncation=True)
    results = nlp(attacked_texts)
    perturbed_output_utility = np.array([int(r['label'].replace("LABEL_", "")) for r in results])
    
    TPs['perturbed_output_privacy'] = perturbed_output_privacy
    TPs['perturbed_output_utility'] = perturbed_output_utility
    TPs['perturbed_text'] = attacked_texts
    TPs['original_text'] = TPs['text']
    TPs.drop(columns=['y_pred_utility', 'y_pred_privacy', 'text'], inplace=True)
    TPs.to_csv(os.path.join(experiment_folder, f"zsts.csv"), index=False)
    end = time.time()
    print(f"Elapsed time: {(end - start):.2f} seconds")
    return TPs


def save_attack_metrics(df: pd.DataFrame, args: dict) -> dict:
    experiment_folder = os.path.join(get_output_folder(args), "zsts_attack")
    summary_filepath = os.path.join(experiment_folder, f"summary_zsts.json")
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
    experiment_folder = os.path.join(get_output_folder(args), "zsts_attack")
    df_path = os.path.join(experiment_folder, f"zsts.csv")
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
        zsts_df = run_baseline(args)
        save_attack_metrics(zsts_df, args)

    """
    self.tokenizer.encode(self.tokenizer.decode([2133]))
    
    
    """