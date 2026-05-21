import os
import numpy as np
import tiktoken
from datasets import load_dataset


def get_wikitext_data(datasets_base_dir):
    """Inspired from https://github.com/tysam-code/hlb-gpt"""
    WIKITEXT_DATA_PATH = os.path.join(datasets_base_dir, "wikitext/")
    train_path = os.path.join(WIKITEXT_DATA_PATH, "train.bin")
    val_path = os.path.join(WIKITEXT_DATA_PATH, "val.bin")
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        os.makedirs(WIKITEXT_DATA_PATH, exist_ok=True)
        print("downloading data and tokenizing (1-2 min)")
        dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
        raw_train_data = "\n".join(dataset["train"]["text"])
        raw_eval_data = "\n".join(dataset["validation"]["text"])

        tokenizer = tiktoken.get_encoding("gpt2")
        raw_tokenized_train = tokenizer.encode_ordinary(raw_train_data)
        raw_tokenized_eval = tokenizer.encode_ordinary(raw_eval_data)

        train_tokenized = np.array(raw_tokenized_train, dtype=np.uint16)
        eval_tokenized = np.array(raw_tokenized_eval, dtype=np.uint16)

        train_tokenized.tofile(train_path)
        eval_tokenized.tofile(val_path)
        print("completed the tokenization process!")

    return {
        "train": train_path,
        "val": val_path,
    }
