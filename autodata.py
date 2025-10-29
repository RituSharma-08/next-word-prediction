from datasets import load_dataset

# Load a pre-existing dataset
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
# # OR
# dataset = load_dataset("bookcorpus")
# # OR for code
# dataset = load_dataset("code_search_net", "python")