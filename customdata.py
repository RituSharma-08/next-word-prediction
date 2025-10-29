# Collect text files from specific domain
# Example: Research papers, news articles, stories

import os
import glob

def load_custom_data(data_dir):
    texts = []
    for file in glob.glob(f"{data_dir}/*.txt"):
        with open(file, 'r', encoding='utf-8') as f:
            texts.append(f.read())
    return texts

texts = load_custom_data("data/raw/")