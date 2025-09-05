import sys
sys.dont_write_bytecode = True
from Federated.privacy_techniques.laplace_dp import laplace_mechanism
from Federated.privacy_techniques.gaussian_dp import gaussian_mechanism

def apply_privacy(value, scheme='none', epsilon=1.0, sensitivity=1.0, delta=None, clip_value=0.5):
    """
    Apply the selected privacy scheme to the value with gradient clipping.
    
    Args:
        value (ndarray): Input value/gradient to privatize
        scheme (str): Privacy scheme ('none', 'laplace', 'gaussian')
        epsilon (float): Privacy budget
        sensitivity (float): L2 sensitivity after clipping
        delta (float): Relaxation parameter for Gaussian mechanism
        clip_value (float): Maximum L2 norm for gradient clipping [-0.5, 0.5]
    
    Returns:
        ndarray: Privatized value with DP guarantees
    """
    if scheme == 'laplace':
        return laplace_mechanism(value, epsilon, sensitivity, clip_value)
    elif scheme == 'gaussian' and delta is not None:
        return gaussian_mechanism(value, epsilon, sensitivity, delta)
    elif scheme == 'none':
        return value
    else:
        print("Select between laplace | gaussian | none")
        return value
