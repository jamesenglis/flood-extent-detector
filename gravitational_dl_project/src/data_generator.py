import numpy as np
import torch
from torch.utils.data import Dataset

class GravitationalDataset(Dataset):
    """
    Dataset generator for gravitational field prediction
    Uses Newton's Law of Universal Gravitation:
    F = G * (m1 * m2) / r^2
    where G = 6.67430e-11 m^3 kg^-1 s^-2
    """
    
    def __init__(self, num_samples=10000, noise_level=0.01):
        """
        Initialize the gravitational dataset
        
        Args:
            num_samples (int): Number of data samples to generate
            noise_level (float): Level of Gaussian noise to add
        """
        self.num_samples = num_samples
        self.noise_level = noise_level
        self.G = 6.67430e-11  # Newton's gravitational constant
        
        # Generate synthetic data
        self.data = self._generate_data()
    
    def _generate_data(self):
        """
        Generate synthetic gravitational data
        Returns: Dictionary containing features and targets
        """
        # Random masses between 1e10 and 1e30 kg (stellar masses)
        m1 = np.random.uniform(1e10, 1e30, self.num_samples)
        m2 = np.random.uniform(1e10, 1e30, self.num_samples)
        
        # Random distances between 1e6 and 1e12 meters (astronomical distances)
        r = np.random.uniform(1e6, 1e12, self.num_samples)
        
        # Calculate gravitational force using Newton's law
        # F = G * (m1 * m2) / r^2
        force = self.G * (m1 * m2) / (r ** 2)
        
        # Add realistic noise
        noise = np.random.normal(0, self.noise_level * np.abs(force))
        force_with_noise = force + noise
        
        # Create feature matrix: [m1, m2, r]
        features = np.column_stack([m1, m2, r])
        
        # Apply logarithmic scaling for better neural network training
        features_log = np.log10(features)
        target_log = np.log10(force_with_noise.reshape(-1, 1))
        
        return {
            'features': features_log.astype(np.float32),
            'targets': target_log.astype(np.float32),
            'original_features': features.astype(np.float32),
            'original_targets': force_with_noise.astype(np.float32)
        }
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return (self.data['features'][idx], 
                self.data['targets'][idx])
    
    def inverse_transform(self, features_log, targets_log):
        """
        Convert log-scaled data back to original scale
        
        Args:
            features_log: Log-scaled features
            targets_log: Log-scaled targets
            
        Returns: Original scale data
        """
        features_original = 10 ** features_log
        targets_original = 10 ** targets_log
        return features_original, targets_original


def physics_informed_loss(predicted_force, masses1, masses2, distances, G=6.67430e-11):
    """
    Physics-informed loss function that incorporates Newton's gravitational law
    
    Args:
        predicted_force: Neural network predictions
        masses1: First mass values
        masses2: Second mass values  
        distances: Distance values
        G: Gravitational constant
        
    Returns: Combined loss (data loss + physics loss)
    """
    # Data loss (MSE between prediction and target)
    data_loss = torch.nn.functional.mse_loss(predicted_force, predicted_force)
    
    # Physics loss: compare with Newton's law prediction
    physics_prediction = G * (masses1 * masses2) / (distances ** 2)
    physics_loss = torch.nn.functional.mse_loss(predicted_force, physics_prediction)
    
    # Combined loss (you can adjust weights)
    total_loss = data_loss + 0.1 * physics_loss

    return total_loss, data_loss, physics_loss
