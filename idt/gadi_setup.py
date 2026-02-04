from torchtext.vocab.vectors import GloVe
from transformers import AutoTokenizer, AutoModelForSequenceClassification, GPT2Tokenizer, GPT2ForSequenceClassification
from textattack.datasets import Dataset
from textattack.models.wrappers import HuggingFaceModelWrapper
from textattack.attack_recipes.textfooler_jin_2019 import TextFoolerJin2019
from textattack.attack_recipes.textbugger_li_2018 import TextBuggerLi2018
from textattack.attack_recipes.a2t_yoo_2021 import A2TYoo2021
from textattack import Attacker, AttackArgs
from textattack.shared.utils import LazyLoader

hub = LazyLoader("tensorflow_hub", globals(), "tensorflow_hub")
hub.load("https://tfhub.dev/google/universal-sentence-encoder/3")
hub.load("https://tfhub.dev/google/universal-sentence-encoder-large/5")

model = AutoModelForSequenceClassification.from_pretrained("distilroberta-base")
tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")
model = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny")
tokenizer = AutoTokenizer.from_pretrained("prajjwal1/bert-tiny")
glove_vec = GloVe(name="6B", dim=50)
model_wrapper = HuggingFaceModelWrapper(model, tokenizer)
TextBuggerLi2018.build(model_wrapper)
TextFoolerJin2019.build(model_wrapper)
A2TYoo2021.build(model_wrapper)
