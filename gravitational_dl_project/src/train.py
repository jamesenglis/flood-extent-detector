import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
import os
from tqdm import tqdm

from data_generator import GravitationalDataset, physics_informed_loss
from model import GravitationalNet, PhysicsInformedGravitationalNet

class GravitationalTrainer:
    """
    Training class for gravitational force prediction model
    """
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the trainer
        
        Args:
            model: Neural network model
            device: Training device (CPU/GPU)
        """
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        
    def train(self, train_loader, val_loader, num_epochs=100, learning_rate=1e-3, 
              use_physics_loss=False, save_path='best_model.pth'):
        """
        Train the gravitational model
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
            learning_rate: Initial learning rate
            use_physics_loss: Whether to use physics-informed loss
            save_path: Path to save the best model
        """
        # Optimizer and scheduler
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
        
        # Loss function
        criterion = nn.MSELoss()
        
        best_val_loss = float('inf')
        
        print("Starting training...")
        for epoch in range(num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_features, batch_targets in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
                batch_features = batch_features.to(self.device)
                batch_targets = batch_targets.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(batch_features)
                
                if use_physics_loss:
                    # Convert features back to linear scale for physics loss
                    features_linear = 10 ** batch_features
                    m1, m2, r = features_linear[:, 0], features_linear[:, 1], features_linear[:, 2]
                    
                    # Use physics-informed loss
                    loss, data_loss, physics_loss = physics_informed_loss(
                        10**outputs, 10**m1, 10**m2, 10**r
                    )
                else:
                    # Standard MSE loss
                    loss = criterion(outputs, batch_targets)
                
                # Backward pass and optimize
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_features, batch_targets in val_loader:
                    batch_features = batch_features.to(self.device)
                    batch_targets = batch_targets.to(self.device)
                    
                    outputs = self.model(batch_features)
                    loss = criterion(outputs, batch_targets)
                    val_loss += loss.item()
            
            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            self.train_losses.append(avg_train_loss)
            self.val_losses.append(avg_val_loss)
            self.learning_rates.append(optimizer.param_groups[0]['lr'])
            
            # Update learning rate
            scheduler.step(avg_val_loss)
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                }, save_path)
            
            print(f'Epoch {epoch+1}/{num_epochs}:')
            print(f'  Train Loss: {avg_train_loss:.6f}')
            print(f'  Val Loss: {avg_val_loss:.6f}')
            print(f'  LR: {optimizer.param_groups[0]["lr"]:.2e}')
            
            if use_physics_loss:
                print(f'  Physics Loss: {physics_loss.item():.6f}')
    
    def plot_training_history(self):
        """Plot training and validation loss history"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training History')
        plt.yscale('log')
        
        plt.subplot(1, 2, 2)
        plt.plot(self.learning_rates)
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule')
        plt.yscale('log')
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main training function"""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Configuration
    config = {
        'num_samples': 10000,  # Reduced for faster training
        'batch_size': 32,
        'num_epochs': 50,
        'learning_rate': 1e-3,
        'hidden_dims': [64, 128, 64],
        'use_physics_loss': True,
        'train_ratio': 0.8
    }
    
    # Generate dataset
    print("Generating gravitational dataset...")
    dataset = GravitationalDataset(num_samples=config['num_samples'])
    
    # Split dataset
    train_size = int(config['train_ratio'] * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    
    # Initialize model
    print("Initializing model...")
    model = PhysicsInformedGravitationalNet(
        input_dim=3,
        hidden_dims=config['hidden_dims'],
        output_dim=1,
        dropout_rate=0.1
    )
    
    # Initialize trainer
    trainer = GravitationalTrainer(model)
    
    # Train model
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['num_epochs'],
        learning_rate=config['learning_rate'],
        use_physics_loss=config['use_physics_loss'],
        save_path='best_gravitational_model.pth'
    )
    
    # Plot training history
    trainer.plot_training_history()
    
    print("Training completed!")
    print(f"Final training loss: {trainer.train_losses[-1]:.6f}")
    print(f"Final validation loss: {trainer.val_losses[-1]:.6f}")

if __name__ == "__main__":
    main()
