# From the current folder: pytest --cov=. .

import pathlib
import os

import numpy as np
import pytest
from pandas import DataFrame
from torchtext.vocab.vectors import GloVe
from transformers import AutoModelForSequenceClassification

import run_idt as attack
import run_baselines as baseline
import utils as utils
import shadows_captum as shadows


########### TEST UTILS ###########

def test_get_output_folder():
    args = {"project_folder": "/home/user/project/privacy_attack", 'dataset': 'foo', "experiment_name":"exp_0"}
    assert "/home/user/project/privacy_attack/experiments/foo/exp_0" == utils.get_output_folder(args)


dfe = [("app_reviews",False, {"privacy": "sentiment", "utility": "topic", "text": "review", "dataset": "app_reviews"}), 
       ("shakespeare", False, {"privacy": "style", "utility": "topic", "text": "sentence", "dataset": "shakespeare"}),
       ("app_reviews",True, {"privacy": "topic", "utility": "sentiment", "text": "review", "dataset": "app_reviews"}), 
       ("shakespeare", True, {"privacy": "topic", "utility": "style", "text": "sentence", "dataset": "shakespeare"}),
       ("toefl",False, {"privacy": "l1_code", "utility": "topic_code", "text": "sentence", "dataset": "toefl"}), 
       ("trustpilot", False, {"privacy": "gender_code", "utility": "rating_code", "text": "sentence", "dataset": "trustpilot"}),
       ("toefl",True, {"privacy": "topic_code", "utility": "l1_code", "text": "sentence", "dataset": "toefl"}), 
       ("trustpilot", True, {"privacy": "rating_code", "utility": "gender_code", "text": "sentence", "dataset": "trustpilot"})
      ]
@pytest.mark.parametrize("dataset,flip,expected", dfe)
def test_get_columns_by_dataset(dataset, flip, expected):
    cols = utils.get_columns_by_dataset(dataset, flip)
    assert cols == expected


@pytest.mark.parametrize("dataset", ["app_reviews", "shakespeare"])
def test_load_data(dataset):
    project_folder = os.path.join(pathlib.Path().resolve())  # "/home/pedro/Projects/PrivacyAttack/privacy_attack"
    target_train_df, target_eval_df, target_test_df, attacker_train_df, attacker_eval_df = \
    utils.load_data(project_folder, dataset, debug=False)
    assert isinstance(target_train_df, DataFrame)
    assert isinstance(target_eval_df, DataFrame)
    assert isinstance(target_test_df, DataFrame)
    assert isinstance(attacker_train_df, DataFrame)
    assert isinstance(attacker_eval_df, DataFrame)
    assert target_train_df.shape[0] == attacker_train_df.shape[0]
    assert attacker_train_df.shape[0] > attacker_eval_df.shape[0]
    assert target_train_df.shape[0] > target_test_df.shape[0]
    assert target_train_df.shape[0] > target_eval_df.shape[0]

    cols = utils.get_columns_by_dataset(dataset)
    del cols['dataset']
    for k, v in cols.items():
        assert v in target_train_df.columns



########### TEST ATTACK ###########


def test_pos_tags_match():
    # See tags here: https://stackoverflow.com/questions/15388831/what-are-all-possible-pos-tags-of-nltk
    assert attack.pos_tags_match("this is a sentence", "this is a sentence") is True
    assert attack.pos_tags_match("this is a string", "this is a sentence") is True
    assert attack.pos_tags_match("this is a string", "this are a sentence") is True
    assert attack.pos_tags_match("my is a string", "this universe a sentence") is False
    assert attack.pos_tags_match("this is a sentence", "this is a") is False
    assert attack.pos_tags_match("mark likes to mark exams", "john likes to assess exams") is True
    assert attack.pos_tags_match("planet my pet and no one else", "loving my pet and no one else") is False
    assert attack.pos_tags_match("loving my pet and no one else", "planet my pet and no one else") is False
    assert attack.pos_tags_match("planet my pet and no one else", "loving my pet and no one else", True) is True
    assert attack.pos_tags_match("loving my pet and no one else", "planet my pet and no one else", True) is True


def test_extract_words_from_tuples():
    explanation = [('account', -0.2395),
                   ('access', -0.1751),
                   ('this', 0.0898),
                   ('that', 0.0658),
                   ('have', 0.0554),
                   ('my', -0.0551),
                   ('back', -0.0539),
                   ('the', 0.0491),
                   ('devices', -0.0489),
                   ('because', -0.0453),
                   ('accounts', -0.0451),
                   ('changed', -0.0442),
                   ('serious', -0.0441),
                   ('issues', -0.0416),
                   ('support', 0.0359)]
    words = attack._extract_words_from_tuples(explanation, n_words=6)
    assert words == ['this', 'that', 'have', 'the', 'support', 'issues']
    words = attack._extract_words_from_tuples(explanation[0:4], n_words=6)
    assert words == ['this', 'that', 'access', 'account']

    words = attack._extract_words_from_tuples(explanation, n_words=.4)
    assert words == ['this', 'that', 'have', 'the', 'support', 'issues']
    words = attack._extract_words_from_tuples(explanation, n_words=.5)
    assert words == ['this', 'that', 'have', 'the', 'support', 'issues', 'serious']

    words = attack._extract_words_from_tuples(explanation, n_words=0)
    assert words == ['this', 'that', 'have', 'the', 'support']


def test_search_candidate_words():
    glove_vec = GloVe(name="6B", dim=50)
    W = ['soccer', 'footbal', 'president', 'swimming', 'there']
    candidates = attack._search_candidate_words(W, glove_vec, n_candidates_per_token=5)
    assert isinstance(candidates, dict)
    for word in W:
        assert word in candidates
        assert word in candidates[word]
        assert len(candidates[word]) == 5
    assert len(candidates) == len(W)


def test_get_final_candidates():
    glove_vec = GloVe(name="6B", dim=50)
    explanation_priv = [('is', 0.018413107059205947), ('from', -0.013951957933372987), ('it', 0.009993302331026565), ('far', 0.0021052913239197075), ('head', 0.0013570063142046094), ('the', 0.0004958539898497504)]
    explanation_util = [('head', -0.016114329401570572), ('is', -0.009415338850453607), ('the', 0.007740837876061159), ('far', 0.007508359113977177), ('it', -0.006040425995451319), ('from', 0.0049612535042115775)]
    args = {'n_candidates_per_token': 100, 'n_words_priv': .25, 'n_words_util': 2, 'ablation': 0}
    candidates_priv, candidates_util, final_candidates = attack.get_final_candidates(args, explanation_priv, explanation_util, glove_vec)
    assert len(final_candidates) == 1
    assert isinstance(final_candidates, dict)
    assert 'is' in final_candidates


def test_adversarial_keep_correctly_classified():
    to_keep = ["First text", 'second text', "today is cold", "tomorrow is Easter"]
    adversarial = attack.Adversarial()
    adversarial.add("First text", 0, 0, "Secsond text", 0, 0)
    adversarial.add("second text", 1, 1, "Third text", 1, 1)
    adversarial.add("today is cold", 2, 2, "today is warm", 2, 2)
    adversarial.add("tomorrow is Easter", 3, 3, "tomorrow is NYE", 3, 3)
    adversarial.add("It shouldnt be here", 4, 4, "Its here", 4, 4)
    adversarial.keep_these_texts(to_keep)
    assert len(adversarial.text) == len(to_keep)
    assert len(adversarial.privacy_label) == len(to_keep)
    assert len(adversarial.utility_label) == len(to_keep)
    assert len(adversarial.adversarial_text) == len(to_keep)
    assert "It shouldnt be here" not in adversarial.text
    assert "Its here" not in adversarial.adversarial_text
    assert 4 not in adversarial.utility_label
    assert 4 not in adversarial.privacy_label



def test_attack_sentences():
    glove_vec = GloVe(name="6B", dim=50)
    example_sentence1 = 'The rubber is finally hitting the road and the state government is homing on Metro stations to prioritise housing development and density.'
    W1 = ['government', 'homing', 'stations', 'housing','Metro','development','density.']
    final_candidates1 = attack._search_candidate_words(W1, glove_vec, 10)
    
    example_sentence2 = 'Lotto officials are on the hunt for a ticket holder in Sydney south who has failed'
    W2 = ['Lotto', 'Sydney', 'failed']
    final_candidates2 = attack._search_candidate_words(W1, glove_vec, 10)

    model_priv = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=4)
    predictor_priv = shadows.build_predictor_pipeline(model_priv, "prajjwal1/bert-tiny")
    model_util = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=2)
    predictor_util = shadows.build_predictor_pipeline(model_util, "prajjwal1/bert-tiny")
    example_sentences = [example_sentence1, example_sentence2]
    final_candidates = [final_candidates1, final_candidates2]
    adv_predictions = attack.attack_sentences(example_sentences, [0,0], [0,1], None, final_candidates, predictor_priv, predictor_util, -1)
    assert adv_predictions is not None
    


########### TEST BASELINE ###########

def test_get_output_folder_baseline():
    args = {"project_folder": "/home/user/project/privacy_attack", "dataset": "shakespeare", "experiment_name":"exp_0"}
    assert "/home/user/project/privacy_attack/experiments/shakespeare/exp_0" == baseline.get_output_folder(args)


########### TEST CAPTUM ###########

def test_predict():
    model = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=3)
    predictor = shadows.build_predictor_pipeline(model, "prajjwal1/bert-tiny")
    
    sentences = ["This is the first", "My bad", "Well done", "The Moon and the Earth are"]

    y_pred = predictor(sentences)
    assert isinstance(y_pred, list)
    assert len(y_pred) == 4
    assert isinstance(y_pred[0], tuple)
    assert isinstance(y_pred[0][0], int)
    assert isinstance(y_pred[0][1], float)


def test_run_through():
    utils.make_deterministic()
    model_name = "prajjwal1/bert-tiny"
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
    texts = ["This is the first", "My bad", "Well done", "The Moon and the Earth are"]
    y_true = [1,0,2,0]
    y_pred = [0,0,0,0]

    explanations = shadows.run_through(model, model_name, texts, y_true)
    assert isinstance(explanations, shadows.Explanation)
    assert len(explanations) == 4
    for t in texts: assert  t in explanations.texts
    for i in range(len(y_true)): assert  explanations.y_true[i] == y_true[i]
    for i in range(len(y_pred)): assert  explanations.y_pred[i] == y_pred[i]
    for i in range(len(y_true)):
        if explanations.y_true[i] == explanations.y_pred[i]:
            assert len(explanations.tokenized_texts[i]) == len(explanations.word_attributions[i])
        else:  # There is no explanation for misclassified sentences!
            assert explanations.tokenized_texts[i] is None
            assert explanations.word_attributions[i] is None
    for i in range(len(y_true)):
        if explanations.y_true[i] == explanations.y_pred[i]:
            assert len(explanations.token2score[i]) + 2 == len(explanations.word_attributions[i])  # CLS and SEP are removed
            assert isinstance(explanations.token2score[i], list)  # [('this', 0.0980099347327632), ('is', -0.928784916267289), ('the', -0.28052068845326633), ('first', -0.2214966712114425)]
            assert isinstance(explanations.token2score[i][0], tuple)
            assert isinstance(explanations.token2score[i][0][0], str)
            assert isinstance(explanations.token2score[i][0][1], float)
