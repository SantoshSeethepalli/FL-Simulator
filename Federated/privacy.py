import sys
sys.dont_write_bytecode = True
import numpy as np

def apply_privacy(value, scheme='none', epsilon=1.0, sensitivity=1.0, delta=None):
    """Simple privacy mechanism"""
    if scheme == 'none':
        return value
    elif scheme == 'laplace':
        scale = sensitivity / epsilon
        noise = np.random.laplace(0, scale, size=value.shape)
        return value + noise
    elif scheme == 'gaussian' and delta is not None:
        scale = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
        noise = np.random.normal(0, scale, size=value.shape)
        return value + noise
    else:
        print(f"Unknown privacy scheme: {scheme}")
        return value
