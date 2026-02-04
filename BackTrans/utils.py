from typing import List, Dict
import nltk
import Levenshtein
import os
import torch
from evaluate import load
import tensorflow_hub as hub
from sklearn.metrics.pairwise import cosine_similarity
from transformers import RobertaTokenizer, RobertaForSequenceClassification, pipeline
import spacy
import numpy as np


nlp = spacy.load("en_core_web_md")
bertscore = load("bertscore")
rouge_scorer = load("rouge")
bleu_scorer = load("bleu")
meteor_scorer = load('meteor')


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
        if 'TRANSFORMERS_OFFLINE' in os.environ:
            use_module_url = "/scratch/yp42/opacus_nlp/experiments/lamp_attack/google_use"
        else:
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
            "rouge1": eval(str(rouge1)), "rouge2": eval(str(rouge2)), "rougeL": eval(str(rougeL))}

