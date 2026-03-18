from datasets import load_from_disk
from datasets import Dataset
from pdb import set_trace as T

dataset = load_from_disk("data/pre_train/webnovel-chinese")

#dataset = Dataset.from_file("data/tiger-bot/train/data-00000-of-00117.arrow")

print(dataset['train'][0]['text'])