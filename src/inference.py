import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import os


def load_model():
    """Load the trained model from checkpoints"""
    checkpoint_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'checkpoints')
    
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(
            f"❌ Checkpoint directory not found: {checkpoint_dir}\n"
            "Please train the model first: python src/train.py"
        )
    
    # Find all checkpoint directories
    checkpoints = [d for d in os.listdir(checkpoint_dir) 
                   if os.path.isdir(os.path.join(checkpoint_dir, d))]
    
    if not checkpoints:
        raise FileNotFoundError(
            f"❌ No checkpoints found in {checkpoint_dir}\n"
            "Please train the model first by running: python src/train.py"
        )
    
    # Use the latest checkpoint
    checkpoints.sort()
    latest_checkpoint = checkpoints[-1]
    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
    
    print(f"📂 Loading model from: {checkpoint_path}")
    
    # Load model and tokenizer
    model = GPT2LMHeadModel.from_pretrained(checkpoint_path)
    tokenizer = GPT2Tokenizer.from_pretrained(checkpoint_path)
    
    return model, tokenizer


def predict_next_words(model, tokenizer, text, num_predictions=5, temperature=1.0):
    """Predict next words given input text"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    # Tokenize input
    inputs = tokenizer.encode(text, return_tensors='pt').to(device)
    
    # Generate predictions
    with torch.no_grad():
        outputs = model(inputs)
        predictions = outputs.logits[0, -1, :]
    
    # Apply temperature
    predictions = predictions / temperature
    
    # Get top predictions
    probs = torch.nn.functional.softmax(predictions, dim=-1)
    top_probs, top_indices = torch.topk(probs, num_predictions)
    
    # Convert to words
    results = []
    for prob, idx in zip(top_probs, top_indices):
        word = tokenizer.decode([idx])
        results.append({
            'word': word,
            'probability': prob.item()
        })
    
    return results


def generate_text(model, tokenizer, prompt, max_length=50, temperature=0.8, top_k=50):
    """Generate text continuation"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    # Generate
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            num_return_sequences=1
        )
    
    # Decode
    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    
    return generated_text


def interactive_mode(model, tokenizer):
    """Interactive prediction mode"""
    print("\n" + "="*70)
    print("INTERACTIVE MODE")
    print("="*70)
    print("Enter text to get next word predictions (or 'quit' to exit)")
    print("Commands:")
    print("  - Type text for next word predictions")
    print("  - 'generate: <text>' for text generation")
    print("  - 'quit' to exit")
    print("="*70 + "\n")
    
    while True:
        text = input("📝 Your text: ").strip()
        
        if text.lower() == 'quit':
            print("\n👋 Goodbye!")
            break
        
        if not text:
            continue
        
        # Check if user wants text generation
        if text.lower().startswith('generate:'):
            prompt = text[9:].strip()
            if prompt:
                print("\n🤖 Generating text...\n")
                generated = generate_text(model, tokenizer, prompt, max_length=100)
                print(f"Generated: {generated}\n")
                print("-" * 70)
            continue
        
        # Next word predictions
        print("\n🔮 Top 5 next word predictions:\n")
        predictions = predict_next_words(model, tokenizer, text, num_predictions=5)
        
        for i, pred in enumerate(predictions, 1):
            bar_length = int(pred['probability'] * 50)
            bar = '█' * bar_length
            print(f"{i}. '{pred['word']}' [{bar:<50}] {pred['probability']*100:.2f}%")
        
        print("\n" + "-" * 70 + "\n")


def demo_predictions(model, tokenizer):
    """Run demo predictions"""
    print("\n" + "="*70)
    print("DEMO PREDICTIONS")
    print("="*70)
    
    test_texts = [
        "The weather today is",
        "I love to eat",
        "Machine learning is",
        "The quick brown fox",
        "In the year 2024"
    ]
    
    for text in test_texts:
        print(f"\n📝 Input: '{text}'")
        print("🔮 Predictions:")
        
        predictions = predict_next_words(model, tokenizer, text, num_predictions=5)
        
        for i, pred in enumerate(predictions, 1):
            print(f"   {i}. '{pred['word']}' ({pred['probability']*100:.2f}%)")
        
        print("-" * 70)


def main():
    """Main inference function"""
    print("\n" + "="*70)
    print("GPT-2 NEXT WORD PREDICTION - INFERENCE")
    print("="*70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🚀 Running on: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load model
    print("\n🤖 Loading trained model...")
    try:
        model, tokenizer = load_model()
        print("✓ Model loaded successfully!")
    except FileNotFoundError as e:
        print(f"\n{e}")
        return
    
    # Run demo
    demo_predictions(model, tokenizer)
    
    # Interactive mode
    print("\n" + "="*70)
    response = input("Start interactive mode? (y/n): ").strip().lower()
    if response == 'y':
        interactive_mode(model, tokenizer)
    else:
        print("\n👋 Done! Run 'python app/demo.py' for the web interface.")


if __name__ == "__main__":
    main()