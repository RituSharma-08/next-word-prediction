import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt

# Import our data preprocessing
from data_preprocessing import prepare_data


class Trainer:
    def __init__(self, model, train_loader, val_loader, tokenizer, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.config = config
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Enable GPU optimizations
        if self.device.type == 'cuda':
            torch.backends.cudnn.benchmark = True
            torch.cuda.empty_cache()
        
        self.model.to(self.device)
        
        print(f"\n🚀 Training on: {self.device}")
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            print(f"💡 GPU memory optimization enabled")
        else:
            print("⚠️  WARNING: Running on CPU. Training will be slow!")
            print("   Install PyTorch with CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu118")
        
        # Setup optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Setup scheduler
        total_steps = len(train_loader) * config['epochs']
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config['warmup_steps'],
            num_training_steps=total_steps
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
        # Create checkpoint directory
        os.makedirs(config['checkpoint_dir'], exist_ok=True)
        os.makedirs('results/plots', exist_ok=True)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        accumulation_steps = 4  # Simulate batch_size of 8 (2*4)
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch + 1}/{self.config['epochs']}",
            leave=True
        )
        
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids  # Language modeling uses input as labels
            )
            
            loss = outputs.loss / accumulation_steps  # Scale loss
            total_loss += loss.item() * accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Update weights every accumulation_steps
            if (batch_idx + 1) % accumulation_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['max_grad_norm']
                )
                
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                # Clear GPU cache periodically
                if self.device.type == 'cuda' and batch_idx % 100 == 0:
                    torch.cuda.empty_cache()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item() * accumulation_steps:.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
            
            # Save learning rate
            if batch_idx % 100 == 0:
                self.history['learning_rate'].append(self.scheduler.get_last_lr()[0])
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating", leave=False):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids
                )
                
                total_loss += outputs.loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def save_checkpoint(self, epoch, val_loss):
        """Save model checkpoint"""
        checkpoint_path = os.path.join(
            self.config['checkpoint_dir'],
            f"checkpoint_epoch_{epoch + 1}"
        )
        
        print(f"\n💾 Saving checkpoint to {checkpoint_path}")
        self.model.save_pretrained(checkpoint_path)
        self.tokenizer.save_pretrained(checkpoint_path)
        
        # Save training history
        history_path = os.path.join(checkpoint_path, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"✓ Checkpoint saved!")
    
    def plot_training_curves(self):
        """Plot training and validation loss"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        epochs = range(1, len(self.history['train_loss']) + 1)
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Learning rate
        ax2.plot(self.history['learning_rate'], 'g-', linewidth=2)
        ax2.set_xlabel('Step (x100)', fontsize=12)
        ax2.set_ylabel('Learning Rate', fontsize=12)
        ax2.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = 'results/plots/training_curves.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Training curves saved to {plot_path}")
        plt.close()
    
    def train(self):
        """Main training loop"""
        print("\n" + "="*70)
        print("STARTING TRAINING")
        print("="*70)
        print(f"📊 Model parameters: {sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M")
        print(f"📚 Training batches: {len(self.train_loader)}")
        print(f"📚 Validation batches: {len(self.val_loader)}")
        print(f"🎯 Epochs: {self.config['epochs']}")
        print(f"📖 Batch size: {self.config['batch_size']}")
        print(f"🔥 Learning rate: {self.config['learning_rate']}")
        print("="*70 + "\n")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.config['epochs']):
            # Training
            train_loss = self.train_epoch(epoch)
            self.history['train_loss'].append(train_loss)
            
            # Validation
            val_loss = self.validate()
            self.history['val_loss'].append(val_loss)
            
            # Print epoch summary
            print(f"\n📈 Epoch {epoch + 1} Summary:")
            print(f"   Train Loss: {train_loss:.4f}")
            print(f"   Val Loss:   {val_loss:.4f}")
            
            # Save checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"   🌟 New best validation loss!")
                self.save_checkpoint(epoch, val_loss)
            
            # Plot training curves
            self.plot_training_curves()
            
            print("-" * 70)
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE!")
        print("="*70)
        print(f"🏆 Best Validation Loss: {best_val_loss:.4f}")
        print(f"📁 Model saved in: {self.config['checkpoint_dir']}")
        print("="*70 + "\n")


def main():
    """Main training function"""
    
    # Configuration optimized for RTX 3050 (4GB VRAM)
    config = {
        'batch_size': 2,  # Reduced for 4GB VRAM
        'epochs': 3,
        'learning_rate': 5e-5,
        'weight_decay': 0.01,
        'warmup_steps': 500,
        'max_grad_norm': 1.0,
        'max_length': 64,  # Reduced sequence length for memory
        'checkpoint_dir': 'models/checkpoints'
    }
    
    print("\n" + "="*70)
    print("GPT-2 NEXT WORD PREDICTION - TRAINING SCRIPT")
    print("="*70)
    
    # Prepare data
    print("\n📦 Loading and preprocessing data...")
    train_loader, val_loader, tokenizer = prepare_data(
        batch_size=config['batch_size'],
        max_length=config['max_length']
    )
    
    # Load model
    print("\n🤖 Loading GPT-2 model...")
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    print(f"✓ Model loaded: GPT-2 (117M parameters)")
    
    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, tokenizer, config)
    
    # Start training
    trainer.train()
    
    print("\n🎉 All done! Your model is ready for inference.")
    print("Next steps:")
    print("1. Run evaluation: python src/evaluate.py")
    print("2. Test predictions: python src/inference.py")
    print("3. Launch demo: python app/demo.py")


if __name__ == "__main__":
    main()