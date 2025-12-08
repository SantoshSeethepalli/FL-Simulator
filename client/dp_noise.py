import torch
from math import sqrt
from config import DP_EPSILON, DP_DELTA, DP_SENSITIVITY


def apply_dp_laplace(before, after):
    scale = DP_SENSITIVITY / DP_EPSILON

    laplace = torch.distributions.Laplace(loc=0.0, scale=scale)

    out = {}
    with torch.no_grad():
        for k in after:
            t = after[k]
            if torch.is_floating_point(t):
                noise = laplace.sample(t.shape).to(t.device)
                out[k] = t + noise
            else:
                out[k] = t.clone()
    return out



def apply_dp_gaussian(before, after):
    """
    Gaussian mechanism:
    sigma = sqrt(2 * ln(1.25/delta)) * sensitivity / epsilon
    """
    sigma = sqrt(2 * torch.log(torch.tensor(1.25 / DP_DELTA))) * (DP_SENSITIVITY / DP_EPSILON)
    sigma = float(sigma)  # ensure Python float

    out = {}
    with torch.no_grad():
        for k in after:
            t = after[k]
            if torch.is_floating_point(t):
                noise = torch.randn_like(t) * sigma
                out[k] = t + noise
            else:
                out[k] = t.clone()
    return out
