import torch
import torch.nn as nn
import torch.nn.functional as F

class GravitationalNet(nn.Module):
    """
    Neural network for predicting gravitational forces
    Architecture: Feedforward network with residual connections
    """
    
    def __init__(self, input_dim=3, hidden_dims=[64, 128, 64], output_dim=1, dropout_rate=0.1):
        """
        Initialize the gravitational neural network
        
        Args:
            input_dim (int): Number of input features (m1, m2, r)
            hidden_dims (list): List of hidden layer dimensions
            output_dim (int): Number of output values (gravitational force)
            dropout_rate (float): Dropout rate for regularization
        """
        super(GravitationalNet, self).__init__()
        
        self.G = nn.Parameter(torch.tensor(6.67430e-11))  # Learnable gravitational constant
        self.dropout_rate = dropout_rate
        
        # Build the network layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        self.hidden_layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(prev_dim, output_dim)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: Input tensor [batch_size, 3] containing [log10(m1), log10(m2), log10(r)]
            
        Returns: Predicted gravitational force in log scale
        """
        # Pass through hidden layers
        for layer in self.hidden_layers:
            x = layer(x)
        
        # Output layer
        output = self.output_layer(x)
        
        return output
    
    def predict_physical(self, masses1, masses2, distances):
        """
        Make predictions in physical units (not log scale)
        
        Args:
            masses1: First mass values in kg
            masses2: Second mass values in kg
            distances: Distance values in meters
            
        Returns: Gravitational force in Newtons
        """
        # Convert to log scale for network input
        features_log = torch.log10(torch.stack([masses1, masses2, distances], dim=1))
        
        # Network prediction (in log scale)
        force_log = self.forward(features_log)
        
        # Convert back to linear scale
        force_physical = 10 ** force_log
        
        return force_physical


class PhysicsInformedGravitationalNet(GravitationalNet):
    """
    Enhanced model that explicitly incorporates physics knowledge
    """
    
    def __init__(self, *args, **kwargs):
        super(PhysicsInformedGravitationalNet, self).__init__(*args, **kwargs)
        
    def forward_with_physics(self, x, alpha=0.1):
        """
        Forward pass that combines neural network prediction with physics
        
        Args:
            x: Input features [log10(m1), log10(m2), log10(r)]
            alpha: Weight for physics combination
            
        Returns: Physics-informed prediction
        """
        # Neural network prediction
        nn_prediction = self.forward(x)
        
        # Convert back to linear scale for physics calculation
        features_linear = 10 ** x
        m1, m2, r = features_linear[:, 0], features_linear[:, 1], features_linear[:, 2]
        
        # Physics-based prediction (Newton's law)
        physics_prediction = self.G * (m1 * m2) / (r ** 2)
        physics_prediction_log = torch.log10(physics_prediction).unsqueeze(1)
        
        # Combine neural network and physics predictions
        combined_prediction = (1 - alpha) * nn_prediction + alpha * physics_prediction_log
        
        return combined_prediction
