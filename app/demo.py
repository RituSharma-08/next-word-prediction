import gradio as gr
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
            "Please train the model first: python src/train.py"
        )
    
    # Use the latest checkpoint
    checkpoints.sort()
    latest_checkpoint = checkpoints[-1]
    checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
    
    print(f"📂 Loading model from: {checkpoint_path}")
    
    # Load model and tokenizer with local_files_only to avoid HuggingFace Hub lookup
    model = GPT2LMHeadModel.from_pretrained(checkpoint_path, local_files_only=True)
    tokenizer = GPT2Tokenizer.from_pretrained(checkpoint_path, local_files_only=True)
    
    return model, tokenizer, latest_checkpoint

# Load model at startup
print("\n" + "="*70)
print("🚀 LOADING GPT-2 MODEL...")
print("="*70)

try:
    model, tokenizer, checkpoint_name = load_model()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded successfully!")
    print(f"📍 Checkpoint: {checkpoint_name}")
    print(f"🖥️  Device: {device}")
    if device.type == 'cuda':
        print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    print("="*70 + "\n")
    
except Exception as e:
    print(f"\n❌ Error loading model: {e}")
    print("\nPlease train the model first:")
    print("  python src/train.py")
    exit(1)

def predict_next_word(text, num_predictions=5, temperature=1.0):
    """Predict next words given input text"""
    if not text.strip():
        return "⚠️ Please enter some text!"
    
    try:
        input_ids = tokenizer.encode(text, return_tensors='pt').to(device)
        
        with torch.no_grad():
            outputs = model(input_ids)
            predictions = outputs.logits[0, -1, :] / temperature
            probs = torch.softmax(predictions, dim=-1)
            top_probs, top_indices = torch.topk(probs, int(num_predictions))
        
        results = ["### 🔮 Top Predictions:\n"]
        for i, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
            word = tokenizer.decode(idx).strip()
            percentage = prob.item() * 100
            
            # Create a simple progress bar
            bar_length = int(percentage / 2)  # Scale to 50 chars max
            bar = "█" * bar_length + "░" * (50 - bar_length)
            
            results.append(f"**{i}. '{word}'**  \n`{bar}` {percentage:.2f}%\n")
        
        return "\n".join(results)
    
    except Exception as e:
        return f"❌ Error: {str(e)}"

def generate_text(prompt, max_length=50, temperature=0.8):
    """Generate continuation of text"""
    if not prompt.strip():
        return "⚠️ Please enter a prompt!"
    
    try:
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
        
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_length=int(max_length),
                temperature=float(temperature),
                num_return_sequences=1,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                top_k=50,
                top_p=0.95
            )
        
        generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
        return generated_text
    
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Example texts for quick testing
example_texts = [
    "The future of artificial intelligence is",
    "I love to eat",
    "Machine learning is",
    "The quick brown fox",
    "In the year 2024"
]

example_prompts = [
    "Once upon a time",
    "The best way to learn programming is",
    "Climate change is affecting",
    "In a world where technology"
]

# Create Gradio interface
with gr.Blocks(theme=gr.themes.Soft(), title="GPT-2 Next Word Prediction") as demo:
    gr.Markdown(
        """
        # 🤖 GPT-2 Next Word Prediction System
        ### Fine-tuned GPT-2 model for intelligent text prediction and generation
        """
    )
    
    with gr.Tab("🔮 Next Word Prediction"):
        gr.Markdown("Enter text to see the most likely next words")
        
        with gr.Row():
            with gr.Column(scale=1):
                input_text = gr.Textbox(
                    label="📝 Enter your text",
                    placeholder="Start typing something...",
                    lines=4,
                    value=""
                )
                
                gr.Examples(
                    examples=example_texts,
                    inputs=input_text,
                    label="💡 Try these examples:"
                )
                
                with gr.Row():
                    num_predictions = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="🔢 Number of predictions"
                    )
                    temperature = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=1.0,
                        step=0.1,
                        label="🌡️ Temperature (creativity)"
                    )
                
                predict_btn = gr.Button("🎯 Predict Next Words", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                output_predictions = gr.Markdown(
                    label="Results",
                    value="Results will appear here..."
                )
        
        predict_btn.click(
            fn=predict_next_word,
            inputs=[input_text, num_predictions, temperature],
            outputs=output_predictions
        )
        
        # Also trigger on Enter key
        input_text.submit(
            fn=predict_next_word,
            inputs=[input_text, num_predictions, temperature],
            outputs=output_predictions
        )
    
    with gr.Tab("✨ Text Generation"):
        gr.Markdown("Generate creative text continuations from your prompt")
        
        with gr.Row():
            with gr.Column(scale=1):
                gen_prompt = gr.Textbox(
                    label="📝 Enter prompt",
                    placeholder="Start your story...",
                    lines=4,
                    value=""
                )
                
                gr.Examples(
                    examples=example_prompts,
                    inputs=gen_prompt,
                    label="💡 Try these examples:"
                )
                
                with gr.Row():
                    max_length = gr.Slider(
                        minimum=20,
                        maximum=200,
                        value=50,
                        step=10,
                        label="📏 Max length (tokens)"
                    )
                    gen_temperature = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=0.8,
                        step=0.1,
                        label="🌡️ Temperature"
                    )
                
                generate_btn = gr.Button("✨ Generate Text", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                output_generated = gr.Textbox(
                    label="Generated Text",
                    lines=12,
                    value="Generated text will appear here...",
                    show_copy_button=True
                )
        
        generate_btn.click(
            fn=generate_text,
            inputs=[gen_prompt, max_length, gen_temperature],
            outputs=output_generated
        )
        
        # Also trigger on Enter key
        gen_prompt.submit(
            fn=generate_text,
            inputs=[gen_prompt, max_length, gen_temperature],
            outputs=output_generated
        )
    
    with gr.Tab("ℹ️ About"):
        gr.Markdown(
            f"""
            ## Model Information
            
            - **Model:** GPT-2 (117M parameters)
            - **Checkpoint:** {checkpoint_name}
            - **Device:** {device.type.upper()}
            {'- **GPU:** ' + torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}
            
            ## How to Use
            
            ### Next Word Prediction
            1. Enter some text in the input box
            2. Adjust the number of predictions (1-10)
            3. Adjust temperature for creativity:
               - Lower (0.1-0.5): More predictable, common words
               - Medium (0.6-1.0): Balanced predictions
               - Higher (1.1-2.0): More creative, diverse predictions
            4. Click "Predict Next Words" or press Enter
            
            ### Text Generation
            1. Enter a starting prompt
            2. Set the maximum length (20-200 tokens)
            3. Adjust temperature for creativity
            4. Click "Generate Text" or press Enter
            
            ## Tips
            - Use **lower temperature** (0.3-0.5) for factual, predictable text
            - Use **higher temperature** (1.0-1.5) for creative writing
            - Longer prompts give better context for predictions
            - Try the examples to see the model in action!
            
            ---
            
            Made with ❤️ using Transformers and Gradio
            """
        )
    
    gr.Markdown("---")

# Launch app
if __name__ == "__main__":
    print("🌐 Launching Gradio interface...")
    demo.launch(
        share=False,  # Set to True to create a public link
        server_name="127.0.0.1",
        server_port=3000,
        show_error=True
    )