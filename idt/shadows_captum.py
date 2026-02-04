# https://gist.github.com/davidefiocco/47137f6eb7e3351c9bac4580c2ccc9d4
from typing import List, Tuple, Callable, Any

import numpy as np
import torch
from torch import Tensor
from pandas import DataFrame
from transformers import AutoTokenizer, pipeline
from captum.attr import visualization as viz, LayerIntegratedGradients


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def construct_input_ref_pair(text: str, tokenizer: Callable) -> Tuple[Tensor, Tensor]:
    ref_token_id = tokenizer.pad_token_id  # Generating token reference
    sep_token_id = tokenizer.sep_token_id  # Separator between question and text and it is also added to the end of the text.
    cls_token_id = tokenizer.cls_token_id  # Prepending to the concatenated question-text word sequence
    text_ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=500)
    input_ids = [cls_token_id] + text_ids + [sep_token_id]
    ref_input_ids = [cls_token_id] + [ref_token_id] * len(text_ids) + [sep_token_id]
    return torch.tensor([input_ids], device=device), torch.tensor([ref_input_ids], device=device)


def summarize_attributions(attributions):
    attributions = attributions.sum(dim=-1).squeeze(0)
    attributions = attributions / torch.norm(attributions)
    return attributions


class Explanation():

    def __init__(self) -> None:
        self.texts = []
        self.y_true = []
        self.y_pred = []
        self.word_attributions = []
        self.tokenized_texts = []
        self.token2score = []
    
    def ignore_special_tokens(self):
        def _clean(pairs):
            if pairs is None:  # Missclassified sentence, hence not explained.
                return pairs
            return [(p[0].replace(' ', ''), p[1]) for p in pairs if '[' not in p[0] and '<' not in p[0]]
        self.token2score = [_clean(i) for i in self.token2score]
    
    def add(self, text: str, yt: int, yp: int, scores: Tensor, tokenized_text, pair):
        self.texts.append(text)
        self.y_true.append(yt)
        self.y_pred.append(yp)
        self.word_attributions.append(scores)
        self.tokenized_texts.append(tokenized_text)
        self.token2score.append(pair)

    def __len__(self):
        return len(self.texts)
    
    def to_dict(self):
        return {'y_true': self.y_true, 'y_pred':self.y_pred, 'token2score': self.token2score, 'texts': self.texts,
                'word_attributions': self.word_attributions, 'tokenized_texts': self.tokenized_texts,
                'idx': [i for i in range(len(self.texts))]}
    
    def to_pandas(self):
        return DataFrame.from_dict(self.to_dict())


def run_through(model: Callable, model_name: str, texts: List[str], y_true: List[int]) -> Explanation:
    tokenizer = AutoTokenizer.from_pretrained(model_name, device=device, model_max_length=500)
    model.to(device)
    def custom_forward(inputs):
        preds = model(inputs)[0]
        return torch.max(torch.softmax(preds, dim = 1)).unsqueeze(-1)
    y_pred = []
    explanations = Explanation()
    for text, true_class in zip(texts, y_true):
        input_ids, ref_input_ids = construct_input_ref_pair(text, tokenizer)

        indices = input_ids[0].detach().tolist()
        all_tokens = tokenizer.convert_ids_to_tokens(indices)
        try:
            emb = model.roberta.embeddings
        except:
            try:
                emb = model.bert.embeddings
            except:
                emb = model.distilbert.embeddings
        lig = LayerIntegratedGradients(custom_forward, emb)
        attributions, delta = lig.attribute(inputs=input_ids,
                                    baselines=ref_input_ids,
                                    return_convergence_delta=True)

        score = model(input_ids)[0]
        pred_class = torch.argmax(torch.softmax(score, dim = 1)[0]).item()
        y_pred.append(pred_class)
        if pred_class == true_class:  # Explain!
            tokens = [tokenizer.decode(x) for x in input_ids[0]]  # input_ids: [[101, 32,..,102]]
            attributions_sum = summarize_attributions(attributions)
            score_vis = viz.VisualizationDataRecord(
                                    attributions_sum,
                                    torch.max(torch.softmax(score, dim = 1)),
                                    pred_class,
                                    true_class,
                                    text,
                                    attributions_sum.sum(),       
                                    all_tokens,
                                    delta)
            pair = list(zip(tokens, score_vis.word_attributions.tolist()))
            explanations.add(text, true_class, pred_class, score_vis.word_attributions.tolist(), tokens, pair)
        else:
            explanations.add(text, true_class, pred_class, None, None, None)
    explanations.ignore_special_tokens()
    return explanations


class PredictorT():
    def __init__(self, pipe) -> None:
        self.pipe = pipe
    def __call__(self, texts):
        # [[{'label': 'LABEL_1', 'score': 0.9804248213768005}]] -> [1]
        #return np.array([int(pred[0]['label'].split("_")[1]) for pred in self.pipe(texts)])
        """
        preds = [[{'label': 'LABEL_0', 'score': 0.3637578785419464}],
                 [{'label': 'LABEL_0', 'score': 0.38817882537841797}],
                 [{'label': 'LABEL_0', 'score': 0.3776628375053406}],
                 [{'label': 'LABEL_0', 'score': 0.37668633460998535}]]
        """
        preds = self.pipe(texts)
        """
        return: [(0, 0.3637578785419464),
                 (0, 0.38817882537841797),
                 (0, 0.3776628375053406),
                 (0, 0.37668633460998535)]
        """
        return [(int(pred[0]['label'].split("_")[1]), pred[0]['score']) for pred in self.pipe(texts)]
        


def build_predictor_pipeline(model: Callable, model_name: str, device: str='cuda') -> PredictorT:
    model.to(device)
    pipe_model = pipeline("text-classification", model=model,
                          tokenizer=AutoTokenizer.from_pretrained(model_name, device=device),
                          max_length=512, truncation=True, top_k=1, device=device)
    return PredictorT(pipe_model)
