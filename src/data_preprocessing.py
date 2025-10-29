import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from datasets import load_dataset

class WikiTextDataset(Dataset):
    """Custom Dataset for WikiText data"""
    
    def __init__(self, texts, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        print(f"Processing {len(texts)} texts...")
        
        for i, text in enumerate(texts):
            # Skip empty texts
            if len(text.strip()) < 10:
                continue
            
            # Tokenize
            encoded = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding='max_length',
                return_tensors='pt'
            )
            
            self.examples.append({
                'input_ids': encoded['input_ids'].squeeze(),
                'attention_mask': encoded['attention_mask'].squeeze()
            })
            
            if (i + 1) % 5000 == 0:
                print(f"Processed {i + 1}/{len(texts)} texts")
        
        print(f"✓ Created {len(self.examples)} training examples")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        return self.examples[idx]


def prepare_data(batch_size=4, max_length=128):
    """
    Load and prepare WikiText dataset
    
    Args:
        batch_size: Batch size for training
        max_length: Maximum sequence length
    
    Returns:
        train_loader, val_loader, tokenizer
    """
    
    print("="*60)
    print("LOADING WIKITEXT DATASET")
    print("="*60)
    
    # Load dataset
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
    
    # Initialize tokenizer
    print("\nInitializing GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    # Extract texts (filter out empty ones)
    print("\nExtracting text data...")
    train_texts = [ex['text'] for ex in dataset['train'] if len(ex['text'].strip()) > 10]
    val_texts = [ex['text'] for ex in dataset['validation'] if len(ex['text'].strip()) > 10]
    
    print(f"✓ Training texts: {len(train_texts)}")
    print(f"✓ Validation texts: {len(val_texts)}")
    
    # Create datasets
    print("\n" + "="*60)
    print("CREATING TRAINING DATASET")
    print("="*60)
    train_dataset = WikiTextDataset(train_texts, tokenizer, max_length)
    
    print("\n" + "="*60)
    print("CREATING VALIDATION DATASET")
    print("="*60)
    val_dataset = WikiTextDataset(val_texts, tokenizer, max_length)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Set to 0 for Windows compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    print("\n" + "="*60)
    print("DATA PREPARATION COMPLETE")
    print("="*60)
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}")
    print(f"✓ Vocab size: {tokenizer.vocab_size}")
    print("="*60 + "\n")
    
    return train_loader, val_loader, tokenizer


# Test the preprocessing
if __name__ == "__main__":
    print("Testing data preprocessing...\n")
    
    train_loader, val_loader, tokenizer = prepare_data(batch_size=4, max_length=128)
    
    # Test one batch
    print("Testing first batch:")
    batch = next(iter(train_loader))
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"Attention mask shape: {batch['attention_mask'].shape}")
    
    # Decode sample
    print("\nSample decoded text:")
    sample_ids = batch['input_ids'][0]
    decoded = tokenizer.decode(sample_ids, skip_special_tokens=True)
    print(decoded[:200] + "...")
    
    print("\n✅ Data preprocessing working correctly!")