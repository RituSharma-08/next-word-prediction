from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import os
from spellchecker import SpellChecker

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

# Load model
def load_model():
    checkpoint_dir = 'models/checkpoints'
    checkpoints = [d for d in os.listdir(checkpoint_dir) 
                   if os.path.isdir(os.path.join(checkpoint_dir, d))]
    checkpoints.sort()
    latest_checkpoint = checkpoints[-1]
    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
    
    model = GPT2LMHeadModel.from_pretrained(checkpoint_path, local_files_only=True)
    tokenizer = GPT2Tokenizer.from_pretrained(checkpoint_path, local_files_only=True)
    
    return model, tokenizer

print("Loading model...")
model, tokenizer = load_model()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()
print(f"Model loaded on {device}")

# Initialize spell checker
spell = SpellChecker()

@app.route('/suggest', methods=['POST'])
def suggest_words():
    """Get next word suggestions"""
    try:
        data = request.json
        text = data.get('text', '')
        num_predictions = data.get('num_predictions', 5)
        temperature = data.get('temperature', 1.0)
        
        if not text.strip():
            return jsonify({'suggestions': [], 'spell_correction': None})
        
        # Get last word for spell check
        words = text.strip().split()
        last_word = words[-1].lower() if words else ''
        
        # Spell check
        spell_correction = None
        if len(last_word) > 2 and last_word not in spell:
            correction = spell.correction(last_word)
            if correction != last_word:
                spell_correction = correction
        
        # Get predictions
        input_ids = tokenizer.encode(text, return_tensors='pt').to(device)
        
        with torch.no_grad():
            outputs = model(input_ids)
            predictions = outputs.logits[0, -1, :] / temperature
            probs = torch.softmax(predictions, dim=-1)
            top_probs, top_indices = torch.topk(probs, num_predictions)
        
        suggestions = []
        for prob, idx in zip(top_probs, top_indices):
            word = tokenizer.decode(idx).strip()
            if word and not word.startswith('<'):  # Filter special tokens
                suggestions.append({
                    'word': word,
                    'probability': float(prob.item())
                })
        
        return jsonify({
            'suggestions': suggestions,
            'spell_correction': spell_correction
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/generate', methods=['POST'])
def generate_text():
    """Generate text continuation"""
    try:
        data = request.json
        prompt = data.get('prompt', '')
        max_length = data.get('max_length', 50)
        temperature = data.get('temperature', 0.8)
        
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
        
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                do_sample=True,
                top_k=50,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated = tokenizer.decode(output[0], skip_special_tokens=True)
        
        return jsonify({'generated_text': generated})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'device': str(device)})

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 TYPING ASSISTANT API STARTING")
    print("="*70)
    print(f"Device: {device}")
    print("Endpoints:")
    print("  - POST /suggest - Get word suggestions")
    print("  - POST /generate - Generate text")
    print("  - GET /health - Health check")
    print("="*70 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)