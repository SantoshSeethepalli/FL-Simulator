import sys
sys.dont_write_bytecode = True
import numpy as np

def laplace_mechanism(value, epsilon, sensitivity, clip_value=0.01):
    """
    Adds Laplace noise to a gradient or value for differential privacy.
    
    Parameters:
        value (np.ndarray): Gradient or value array
        epsilon (float): Privacy budget
        sensitivity (float): Maximum change in value (after clipping)
        clip_value (float): Maximum absolute value for clipping [-clip_value, clip_value]
    """
    # L2 norm clipping with tighter bounds
    value_norm = np.linalg.norm(value)
    if value_norm > clip_value:
        value = value * (clip_value / value_norm)
    
    # Sensitivity is now based on clipped values
    sensitivity = min(sensitivity, 2 * clip_value)
    
    # Compute Laplace noise scale
    scale = sensitivity / epsilon
    
    # Generate and add Laplace noise
    noise = np.random.laplace(loc=0, scale=scale, size=value.shape)
    return value + noise
