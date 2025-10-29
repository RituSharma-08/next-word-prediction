import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from tqdm import tqdm
import os
import numpy as np

# Import data preprocessing
from data_preprocessing import prepare_data


def calculate_perplexity(model, data_loader, device):
    """Calculate perplexity on a dataset"""
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Calculating perplexity"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids
            )
            
            loss = outputs.loss
            total_loss += loss.item() * input_ids.size(0)
            total_tokens += input_ids.size(0)
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    
    return perplexity, avg_loss


def load_best_model(checkpoint_dir='models/checkpoints'):
    """Load the best model checkpoint"""
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_dir}\n"
            "Please train the model first by running: python src/train.py"
        )
    
    # Find all checkpoint directories
    checkpoints = [d for d in os.listdir(checkpoint_dir) 
                   if os.path.isdir(os.path.join(checkpoint_dir, d))]
    
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoints found in {checkpoint_dir}\n"
            "Please train the model first by running: python src/train.py"
        )
    
    # Use the latest checkpoint (you could modify this to use the best one)
    checkpoints.sort()
    latest_checkpoint = checkpoints[-1]
    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
    
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    
    # Load model and tokenizer
    model = GPT2LMHeadModel.from_pretrained(checkpoint_path)
    tokenizer = GPT2Tokenizer.from_pretrained(checkpoint_path)
    
    return model, tokenizer, checkpoint_path


def evaluate_model():
    """Main evaluation function"""
    print("\n" + "="*70)
    print("GPT-2 MODEL EVALUATION")
    print("="*70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🚀 Evaluating on: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load model
    print("\n🤖 Loading trained model...")
    try:
        model, tokenizer, checkpoint_path = load_best_model()
        print(f"✓ Model loaded successfully!")
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        return
    
    model.to(device)
    model.eval()
    
    # Load validation data
    print("\n📦 Loading validation data...")
    config = {
        'batch_size': 4,
        'max_length': 64
    }
    
    _, val_loader, _ = prepare_data(
        batch_size=config['batch_size'],
        max_length=config['max_length']
    )
    
    print(f"✓ Validation batches: {len(val_loader)}")
    
    # Calculate perplexity
    print("\n📊 Calculating perplexity...")
    perplexity, avg_loss = calculate_perplexity(model, val_loader, device)
    
    # Print results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"📈 Validation Loss: {avg_loss:.4f}")
    print(f"📈 Perplexity: {perplexity:.2f}")
    print(f"📁 Model: {checkpoint_path}")
    print("="*70)
    
    # Interpretation
    print("\n💡 Perplexity Interpretation:")
    if perplexity < 20:
        print("   🌟 Excellent! Very low perplexity.")
    elif perplexity < 50:
        print("   ✓ Good! Reasonable perplexity.")
    elif perplexity < 100:
        print("   ⚠️  Fair. Model could benefit from more training.")
    else:
        print("   ❌ High perplexity. Consider training longer or adjusting hyperparameters.")
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("1. Test predictions: python src/inference.py")
    print("2. Launch demo: python app/demo.py")


if __name__ == "__main__":
    evaluate_model()