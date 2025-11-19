import torch
import numpy as np
import matplotlib.pyplot as plt
from model import PhysicsInformedGravitationalNet
from data_generator import GravitationalDataset

class GravitationalPredictor:
    """
    Class for making predictions with trained gravitational model
    """
    
    def __init__(self, model_path, device='cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to saved model checkpoint
            device: Inference device
        """
        self.device = device
        self.model = self._load_model(model_path)
        self.G = 6.67430e-11
    
    def _load_model(self, model_path):
        """Load trained model from checkpoint"""
        # Initialize model architecture (must match training)
        model = PhysicsInformedGravitationalNet(
            input_dim=3,
            hidden_dims=[64, 128, 64],
            output_dim=1,
            dropout_rate=0.0  # No dropout during inference
        )
        
        # Load trained weights
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"Training loss: {checkpoint['train_loss']:.6f}")
        print(f"Validation loss: {checkpoint['val_loss']:.6f}")
        
        return model.to(self.device)
    
    def predict(self, mass1, mass2, distance):
        """
        Predict gravitational force for given parameters
        
        Args:
            mass1: First mass in kg
            mass2: Second mass in kg  
            distance: Distance in meters
            
        Returns: Predicted gravitational force in Newtons
        """
        # Convert to tensor
        features = torch.tensor([[np.log10(mass1), np.log10(mass2), np.log10(distance)]], 
                               dtype=torch.float32).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            prediction_log = self.model(features)
            prediction = 10 ** prediction_log.cpu().numpy()[0, 0]
        
        # Compare with Newton's law
        newton_force = self.G * mass1 * mass2 / (distance ** 2)
        
        return prediction, newton_force
    
    def compare_with_newton(self, test_samples=1000):
        """
        Compare model predictions with Newton's law on test data
        
        Args:
            test_samples: Number of test samples
        """
        # Generate test data
        test_dataset = GravitationalDataset(num_samples=test_samples, noise_level=0.0)
        
        predictions = []
        newton_forces = []
        relative_errors = []
        
        print("Comparing predictions with Newton's law...")
        for i in range(test_samples):
            features = test_dataset.data['original_features'][i]
            m1, m2, r = features
            
            # Model prediction
            pred_force, newton_force = self.predict(m1, m2, r)
            
            predictions.append(pred_force)
            newton_forces.append(newton_force)
            
            # Calculate relative error
            rel_error = abs(pred_force - newton_force) / newton_force
            relative_errors.append(rel_error)
        
        # Plot comparison
        self._plot_comparison(predictions, newton_forces, relative_errors)
        
        return np.mean(relative_errors), np.std(relative_errors)
    
    def _plot_comparison(self, predictions, newton_forces, relative_errors):
        """Plot comparison between model predictions and Newton's law"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Scatter plot: predictions vs Newton
        axes[0].scatter(newton_forces, predictions, alpha=0.6)
        axes[0].plot([min(newton_forces), max(newton_forces)], 
                    [min(newton_forces), max(newton_forces)], 'r--', linewidth=2)
        axes[0].set_xlabel("Newton's Law Force (N)")
        axes[0].set_ylabel('Model Prediction (N)')
        axes[0].set_title('Predictions vs Newton's Law')
        axes[0].set_xscale('log')
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3)
        
        # Relative error distribution
        axes[1].hist(relative_errors, bins=50, alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('Relative Error')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Relative Error Distribution')
        axes[1].grid(True, alpha=0.3)
        
        # Error vs force magnitude
        axes[2].scatter(newton_forces, relative_errors, alpha=0.6)
        axes[2].set_xlabel("Newton's Law Force (N)")
        axes[2].set_ylabel('Relative Error')
        axes[2].set_title('Error vs Force Magnitude')
        axes[2].set_xscale('log')
        axes[2].set_yscale('log')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('prediction_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Mean relative error: {np.mean(relative_errors):.6f}")
        print(f"Std of relative error: {np.std(relative_errors):.6f}")

def main():
    """Main prediction function"""
    # Initialize predictor
    predictor = GravitationalPredictor('best_gravitational_model.pth')
    
    # Test with some astronomical examples
    test_cases = [
        # (mass1_kg, mass2_kg, distance_m, description)
        (5.97e24, 7.35e22, 3.84e8, "Earth-Moon system"),
        (1.99e30, 5.97e24, 1.50e11, "Sun-Earth system"),
        (1.99e30, 1.90e27, 7.78e11, "Sun-Jupiter system"),
        (1.99e30, 1.99e30, 1.00e12, "Binary star system"),
    ]
    
    print("Gravitational Force Predictions:")
    print("=" * 80)
    print(f"{'System':<20} {'Mass1 (kg)':<15} {'Mass2 (kg)':<15} {'Distance (m)':<15} {'Predicted F (N)':<20} {'Newton F (N)':<20} {'Rel Error':<10}")
    print("-" * 80)
    
    for mass1, mass2, distance, description in test_cases:
        pred_force, newton_force = predictor.predict(mass1, mass2, distance)
        rel_error = abs(pred_force - newton_force) / newton_force
        
        print(f"{description:<20} {mass1:<15.2e} {mass2:<15.2e} {distance:<15.2e} "
              f"{pred_force:<20.2e} {newton_force:<20.2e} {rel_error:<10.2e}")
    
    # Comprehensive comparison
    print("
" + "=" * 80)
    print("Running comprehensive comparison...")
    mean_error, std_error = predictor.compare_with_newton(test_samples=500)
    print(f"
Overall performance:")
    print(f"Mean relative error: {mean_error:.6f}")
    print(f"Standard deviation: {std_error:.6f}")

if __name__ == "__main__":
    main()
