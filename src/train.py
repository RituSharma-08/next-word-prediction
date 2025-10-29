import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

# Import our data preprocessing
from data_preprocessing import prepare_data


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=3, min_delta=0.001, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, val_loss, epoch):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_epoch = epoch
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f"   ⚠️  EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"   🛑 Early stopping triggered! Best epoch was {self.best_epoch + 1}")
        else:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0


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
        
        # Apply dropout to model for regularization
        self._apply_dropout(config.get('dropout_rate', 0.1))
        
        # Setup optimizer with adjusted weight decay
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            eps=1e-8
        )
        
        # Setup scheduler
        total_steps = len(train_loader) * config['epochs']
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config['warmup_steps'],
            num_training_steps=total_steps
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.get('early_stopping_patience', 3),
            min_delta=config.get('early_stopping_delta', 0.001),
            verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
            'epoch_times': []
        }
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_model_path = None
        
        # Create checkpoint directory
        os.makedirs(config['checkpoint_dir'], exist_ok=True)
        os.makedirs('results/plots', exist_ok=True)
    
    def _apply_dropout(self, dropout_rate):
        """Apply dropout to transformer layers for regularization"""
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.p = dropout_rate
        print(f"✓ Applied dropout rate: {dropout_rate}")
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        accumulation_steps = self.config.get('accumulation_steps', 4)
        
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
                # Gradient clipping (stronger clipping to prevent instability)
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
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save model checkpoint"""
        if is_best:
            checkpoint_path = os.path.join(
                self.config['checkpoint_dir'],
                "best_model"
            )
            print(f"\n💾 Saving BEST model to {checkpoint_path}")
        else:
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
        
        # Save training config
        config_path = os.path.join(checkpoint_path, 'training_config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        
        print(f"✓ Checkpoint saved!")
        
        if is_best:
            self.best_model_path = checkpoint_path
    
    def plot_training_curves(self):
        """Plot training and validation loss with improvements"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        epochs = range(1, len(self.history['train_loss']) + 1)
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss', linewidth=2, marker='o')
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Validation Loss', linewidth=2, marker='s')
        
        # Mark best epoch
        if self.best_val_loss != float('inf'):
            best_epoch_idx = self.history['val_loss'].index(min(self.history['val_loss']))
            ax1.axvline(x=best_epoch_idx + 1, color='green', linestyle='--', 
                       alpha=0.7, label=f'Best Epoch ({best_epoch_idx + 1})')
            ax1.plot(best_epoch_idx + 1, self.history['val_loss'][best_epoch_idx], 
                    'g*', markersize=15, label=f'Best Val Loss: {self.history["val_loss"][best_epoch_idx]:.4f}')
        
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # Add loss difference annotation
        if len(self.history['train_loss']) > 0 and len(self.history['val_loss']) > 0:
            loss_diff = self.history['val_loss'][-1] - self.history['train_loss'][-1]
            color = 'red' if loss_diff > 0.1 else 'orange' if loss_diff > 0 else 'green'
            ax1.text(0.02, 0.98, f'Loss Gap: {loss_diff:.4f}', 
                    transform=ax1.transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', 
                    facecolor=color, alpha=0.3))
        
        # Learning rate
        steps = np.arange(len(self.history['learning_rate']))
        ax2.plot(steps, self.history['learning_rate'], 'g-', linewidth=2)
        ax2.set_xlabel('Step (x100)', fontsize=12)
        ax2.set_ylabel('Learning Rate', fontsize=12)
        ax2.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        
        plt.tight_layout()
        plot_path = 'results/plots/training_curves.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Training curves saved to {plot_path}")
        plt.close()
    
    def train(self):
        """Main training loop with early stopping"""
        print("\n" + "="*70)
        print("STARTING TRAINING WITH REGULARIZATION & EARLY STOPPING")
        print("="*70)
        print(f"📊 Model parameters: {sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M")
        print(f"📚 Training batches: {len(self.train_loader)}")
        print(f"📚 Validation batches: {len(self.val_loader)}")
        print(f"🎯 Epochs: {self.config['epochs']}")
        print(f"📖 Batch size: {self.config['batch_size']}")
        print(f"🔥 Learning rate: {self.config['learning_rate']}")
        print(f"🛡️  Weight decay: {self.config['weight_decay']}")
        print(f"🎲 Dropout rate: {self.config.get('dropout_rate', 0.1)}")
        print(f"⏹️  Early stopping patience: {self.config.get('early_stopping_patience', 3)}")
        print("="*70 + "\n")
        
        for epoch in range(self.config['epochs']):
            import time
            epoch_start = time.time()
            
            # Training
            train_loss = self.train_epoch(epoch)
            self.history['train_loss'].append(train_loss)
            
            # Validation
            val_loss = self.validate()
            self.history['val_loss'].append(val_loss)
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start
            self.history['epoch_times'].append(epoch_time)
            
            # Calculate overfitting metric
            loss_gap = val_loss - train_loss
            
            # Print epoch summary
            print(f"\n📈 Epoch {epoch + 1} Summary:")
            print(f"   Train Loss:     {train_loss:.4f}")
            print(f"   Val Loss:       {val_loss:.4f}")
            print(f"   Loss Gap:       {loss_gap:.4f} {'⚠️ (Overfitting!)' if loss_gap > 0.1 else '✓'}")
            print(f"   Epoch Time:     {epoch_time:.2f}s")
            print(f"   Learning Rate:  {self.scheduler.get_last_lr()[0]:.2e}")
            
            # Save checkpoint if best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                print(f"   🌟 New best validation loss!")
                self.save_checkpoint(epoch, val_loss, is_best=True)
            
            # Also save regular checkpoint
            if (epoch + 1) % self.config.get('save_every', 1) == 0:
                self.save_checkpoint(epoch, val_loss, is_best=False)
            
            # Plot training curves
            self.plot_training_curves()
            
            # Check early stopping
            self.early_stopping(val_loss, epoch)
            if self.early_stopping.early_stop:
                print(f"\n🛑 Training stopped early at epoch {epoch + 1}")
                break
            
            print("-" * 70)
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE!")
        print("="*70)
        print(f"🏆 Best Validation Loss: {self.best_val_loss:.4f}")
        print(f"📁 Best model saved in: {self.best_model_path}")
        print(f"⏱️  Total training time: {sum(self.history['epoch_times']):.2f}s")
        print(f"📊 Average epoch time: {np.mean(self.history['epoch_times']):.2f}s")
        print("="*70 + "\n")


def main():
    """Main training function"""
    
    # Configuration optimized for RTX 3050 (4GB VRAM) with regularization
    config = {
        # Training parameters
        'batch_size': 2,
        'epochs': 10,  # Increased, but early stopping will prevent overfitting
        'accumulation_steps': 4,
        
        # Optimizer parameters
        'learning_rate': 3e-5,  # Reduced from 5e-5 for better convergence
        'weight_decay': 0.05,   # Increased from 0.01 for stronger regularization
        'warmup_steps': 500,
        'max_grad_norm': 0.5,   # Reduced from 1.0 for more stable training
        
        # Model parameters
        'max_length': 64,
        'dropout_rate': 0.2,    # Increased dropout for regularization
        
        # Early stopping
        'early_stopping_patience': 3,     # Stop if no improvement for 3 epochs
        'early_stopping_delta': 0.001,    # Minimum change to qualify as improvement
        
        # Checkpointing
        'checkpoint_dir': 'models/checkpoints',
        'save_every': 1,  # Save checkpoint every epoch
    }
    
    print("\n" + "="*70)
    print("GPT-2 NEXT WORD PREDICTION - IMPROVED TRAINING")
    print("="*70)
    print("\n🔧 IMPROVEMENTS:")
    print("  ✓ Early stopping to prevent overfitting")
    print("  ✓ Increased dropout for regularization")
    print("  ✓ Increased weight decay")
    print("  ✓ Reduced learning rate for stability")
    print("  ✓ Reduced gradient clipping threshold")
    print("  ✓ Best model tracking")
    print("  ✓ Improved visualization with overfitting detection")
    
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
    print("\n📋 Next steps:")
    print(f"1. Best model location: {trainer.best_model_path}")
    print("2. Run evaluation: python src/evaluate.py")
    print("3. Test predictions: python src/inference.py")
    print("4. Launch demo: python app/demo.py")
    print("\n💡 Tips:")
    print("  - Use the 'best_model' checkpoint for inference")
    print("  - Check training_curves.png for overfitting signs")
    print("  - If still overfitting, increase dropout_rate or weight_decay")


if __name__ == "__main__":
    main()