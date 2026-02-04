from typing import List, Tuple
import nltk
import Levenshtein
import string
import os
import json

import pandas as pd
import torch
from evaluate import load
import tensorflow_hub as hub
from sklearn.metrics.pairwise import cosine_similarity
from transformers import RobertaTokenizer, RobertaForSequenceClassification, pipeline
import spacy
import numpy as np



EXPERIMENTS_FOLDER = '/mnt/sdd/PrivacyAttack/privacy_attack/experiments'

nlp = spacy.load("en_core_web_md")
bertscore = load("bertscore")
rouge_scorer = load("rouge")
bleu_scorer = load("bleu")
meteor_scorer = load('meteor')


def compare_sentences(original_sentences, reconstructed_sentences) -> dict:
    def pos_tags_match(sentence1: str, sentence2: str) -> int:
        tags1 = nltk.pos_tag(nltk.word_tokenize(sentence1), tagset='universal')
        tags2 = nltk.pos_tag(nltk.word_tokenize(sentence2), tagset='universal')
        if len(tags1) != len(tags2):
            return 0
        for i in range(len(tags1)):
            if tags1[i][1] != tags2[i][1]:
                return 0
        return 1
    def _cosine_similarity(list1: List[str], list2: List[str]) -> float:
        use_module_url = "https://tfhub.dev/google/universal-sentence-encoder/4"
        use_embed = hub.load(use_module_url)
        embeddings_list1 = use_embed(list1)
        embeddings_list2 = use_embed(list2)
        embeddings_list1 = np.array(embeddings_list1)
        embeddings_list2 = np.array(embeddings_list2)
        similarities = cosine_similarity(embeddings_list1, embeddings_list2)
        mean_similarity = np.mean(similarities)
        std_similarity = np.std(similarities)
        return mean_similarity
    def proportion_perturbed_words(original: str, adversarial: str)-> Tuple[int, float]:
        """This counts the number of words that were
        perturbed and divides by the lenght of the sentence.
        """
        # Split the strings into lists of words
        original = original.translate(str.maketrans('', '', string.punctuation))
        adversarial = adversarial.translate(str.maketrans('', '', string.punctuation))
        words1 = original.split()
        words2 = adversarial.split()
        # Find the minimum length to avoid index out of range errors
        l1 = len(words1)
        l2 = len(words2)
        min_len = min(l1, l2)
        # Count differing words
        differing_words_count = 0
        for i in range(min_len):
            if words1[i] != words2[i]:
                differing_words_count += 1
        # If the lengths are different, consider the remaining words as differing
        differing_words_count += abs(l1 - l2)
        return differing_words_count/l1
    def sentences_grammar(sentences: List[str]) -> List[int]:
        # https://huggingface.co/cointegrated/roberta-large-cola-krishna2020?text=I+like+you.+I+love+you
        device = torch.device('cuda') if torch.cuda.is_available() else 'cpu'
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base', device=device)
        model = RobertaForSequenceClassification.from_pretrained('cointegrated/roberta-large-cola-krishna2020')
        model.to(device)
        nlp = pipeline("text-classification", model=model, tokenizer=tokenizer, device=torch.device(device), max_length=512, truncation=True)
        results = nlp(sentences)
        # Doing 1 - y_pred because model outputs 1 for unacceptable and 0 for acceptable.
        y_pred = np.array([1 - int(r['label'].replace("LABEL_", "")) for r in results])
        return y_pred
    def calculate_f1_bert_score(reference_list: List[str], reformulation_list: List[str]) -> float:
        results = bertscore.compute(predictions=reformulation_list, references=reference_list, lang="en")
        mean_bert_score = np.mean(results['f1'])
        std_bert_score = np.std(results['f1'])
        return mean_bert_score, std_bert_score
    def jaccard_similarity(str1: str, str2: str) -> float:
        # Convert strings to sets of words
        set1 = set(str1.split())
        set2 = set(str2.split())
        # Calculate Jaccard similarity
        intersection_size = len(set1.intersection(set2))
        union_size = len(set1.union(set2))
        # Handle the case where both sets are empty to avoid division by zero
        if union_size == 0:
            return 0.0
        return intersection_size / union_size
    pairs = list(zip(original_sentences, reconstructed_sentences))
    lev_mean = np.mean([Levenshtein.ratio(a, b) for a, b in pairs])
    jaccard_mean = np.mean([jaccard_similarity(a, b) for a, b in pairs])
    
    pos_tag_match = np.mean([pos_tags_match(a, b) for a, b in pairs])
    grammar_judgements = sentences_grammar(reconstructed_sentences)
    correct = sum(grammar_judgements)
    rows = len(reconstructed_sentences)
    grammar_correct = correct / rows

    perturbed = np.mean([proportion_perturbed_words(a, b) for a, b in pairs])

    cos_mean = _cosine_similarity(original_sentences, reconstructed_sentences)
    mean_bertscore, _ = calculate_f1_bert_score(original_sentences, reconstructed_sentences)
    bleuscore = bleu_scorer.compute(predictions=reconstructed_sentences, references=[[s] for s in original_sentences])['bleu']
    meteorscore = meteor_scorer.compute(predictions=reconstructed_sentences, references=original_sentences)['meteor']
    rougeresults = rouge_scorer.compute(predictions=reconstructed_sentences, references=original_sentences, rouge_types=['rouge1', 'rouge2','rougeL'])
    rouge1 = rougeresults["rouge1"]
    rouge2 = rougeresults["rouge2"]
    rougeL = rougeresults["rougeL"]

    return {"cosine_sim": eval(str(cos_mean)), "levenshtein_ratio": eval(str(lev_mean)), "pos_tag_match": eval(str(pos_tag_match)),
            "jaccard": eval(str(jaccard_mean)), "meteor": eval(str(meteorscore)), "adversarial_sentences":eval(str(len(original_sentences))),
            "bertscoref1": eval(str(mean_bertscore)), "bleu": eval(str(bleuscore)), "grammar_correct": eval(str(grammar_correct)),
            "%perturbed_words": eval(str(perturbed)),
            "rouge1": eval(str(rouge1)), "rouge2": eval(str(rouge2)), "rougeL": eval(str(rougeL))}



if __name__ == "__main__":
    DATASETS = 'shakespeare', 'toefl', 'trustpilot', 'trustpilot_age', 'trustpilot_location'
    ATTACKS = 'backtrans_attack', 'adv_backtrans_attack', 'zsts_attack', 'presidio_attack'
    TEXTATTACK = 'bae', 'TextBuggerLi2018', 'TextFooler'
    
    for d in DATASETS:
        for a in ATTACKS:
            experiment_folder = os.path.join(EXPERIMENTS_FOLDER, d, '0', a)
            df_path = os.path.join(experiment_folder, f"{a.replace('_attack','')}.csv")
            if not os.path.exists(df_path):
                print("ERROR",df_path)
                continue
            df = pd.read_csv(df_path)
            df = df[df['original_text']!=df['perturbed_text']]  # Only those which an adv sentence was found.
            reconstructed_sentences = df["perturbed_text"].to_list()
            original_sentences = df["original_text"].to_list()
            #results_dict = compare_sentences(original_sentences, reconstructed_sentences)
            sentence_quality_filepath = os.path.join(experiment_folder, f"sentence_quality.json")
            print(sentence_quality_filepath)
            #with open(sentence_quality_filepath, 'w') as f:
            #    f.write(json.dumps(results_dict, indent=4, sort_keys=True))
        
        #shakespeare/0/attacker_distilroberta-base/atck_1/attacked_sentences.csv
        idt_attacked_path = os.path.join(EXPERIMENTS_FOLDER, d, '0', 'attacker_distilroberta-base/atck_1/attacked_sentences.csv')
        if not os.path.exists(idt_attacked_path):
            print("ERROR",idt_attacked_path)
            continue
        df = pd.read_csv(idt_attacked_path)
        df = df[df['original_text']!=df['adversarial_text']]  # Only those which an adv sentence was found.
        reconstructed_sentences = df["adversarial_text"].to_list()
        original_sentences = df["original_text"].to_list()
        #results_dict = compare_sentences(original_sentences, reconstructed_sentences)
        sentence_quality_filepath = os.path.join(idt_attacked_path.replace('attacked_sentences.csv', 'sentence_quality.json'))
        print(sentence_quality_filepath)
        #with open(sentence_quality_filepath, 'w') as f:
        #    f.write(json.dumps(results_dict, indent=4, sort_keys=True))

        #shakespeare/0/baseline_attack/TextBuggerLi2018_-2
        for ta in TEXTATTACK:
            experiment_folder = os.path.join(EXPERIMENTS_FOLDER, d, '0', "baseline_attack")
            df_path = os.path.join(experiment_folder, f"{ta}_-2/{ta}_full.csv")
            if not os.path.exists(df_path):
                print("ERROR",df_path)
                continue
            df = pd.read_csv(df_path)
            df = df[df['original_text']!=df['perturbed_text']]  # Only those which an adv sentence was found.
            reconstructed_sentences = df["perturbed_text"].to_list()
            original_sentences = df["original_text"].to_list()
            #results_dict = compare_sentences(original_sentences, reconstructed_sentences)
            sentence_quality_filepath = df_path.replace(f"{ta}_full.csv", "sentence_quality.json")
            print(sentence_quality_filepath)
            #with open(sentence_quality_filepath, 'w') as f:
            #    f.write(json.dumps(results_dict, indent=4, sort_keys=True))

        #CusText/privatized_dataset/shakespeare/glove.6B.50d/conservative/eps_10.0_top_20_s1_save_stop_words_False/target_results.csv
        custext_path = '/mnt/sdd/PrivacyAttack/CusText/privatized_dataset'
        target_rec = os.path.join(custext_path, d, 'glove.6B.50d/conservative/eps_10.0_top_20_s1_save_stop_words_False/target_results.csv')
        target_org = os.path.join(EXPERIMENTS_FOLDER.replace('experiments', 'datasets'), d, 'target_test.csv')
        attacked_sentences = pd.read_csv(target_rec)
        org = pd.read_csv(target_org)
        reconstructed_sentences = attacked_sentences["adversarial_sentence"].to_list()
        original_sentences = org["sentence"].to_list()
        pairs = zip(original_sentences, reconstructed_sentences)
        pairs = [x for x in pairs if x[0]!=x[1]]
        original_sentences, reconstructed_sentences = list(zip(*pairs))
        #results_dict = compare_sentences(list(original_sentences), list(reconstructed_sentences))
        sentence_quality_filepath = target_rec.replace('target_results.csv','sentence_quality.json')
        print(sentence_quality_filepath)
        #with open(sentence_quality_filepath, 'w') as f:
        #    f.write(json.dumps(results_dict, indent=4, sort_keys=True))


    # privacy_attack/experiments/shakespeare/0/chatgpt_queries.csv
    chatgpt_path = '/mnt/sdd/PrivacyAttack/privacy_attack/experiments/shakespeare/0/chatgpt_queries.csv'
    df = pd.read_csv(chatgpt_path)
    df = df[df['original_text']!=df['adversarial_text']]
    reconstructed_sentences = df["original_text"].to_list()
    original_sentences = df["adversarial_text"].to_list()
    results_dict = compare_sentences(original_sentences, reconstructed_sentences)
    sentence_quality_filepath = chatgpt_path.replace(f"chatgpt_queries.csv", "sentence_quality.json")
    print(sentence_quality_filepath)
    with open(sentence_quality_filepath, 'w') as f:
        f.write(json.dumps(results_dict, indent=4, sort_keys=True))
