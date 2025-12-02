import torch
from copy import deepcopy
from config import PRIVACY_LEVEL, T_MIN, T_MAX, SIGMA_MIN, SIGMA_MAX


def _compute_privacy_scalars(privacy_level: int):
    p = max(1, min(5, int(privacy_level)))
    p_tilde = (5 - p) / 4.0

    threshold = T_MIN * p_tilde + T_MAX * (1.0 - p_tilde)
    sigma = SIGMA_MIN * (1.0 - p_tilde) + SIGMA_MAX * p_tilde

    return threshold, sigma


def apply_arn(state_dict_before, state_dict_after, privacy_level: int = PRIVACY_LEVEL):
    """
    Applies Adaptive Random Noise (ARN) to parameters based on per-parameter update magnitude.
    Noise is added only where |delta| > threshold.
    """
    threshold, sigma = _compute_privacy_scalars(privacy_level)

    if sigma == 0.0:
        return deepcopy(state_dict_after)

    noised_state = {}

    with torch.no_grad():
        for name, param_after in state_dict_after.items():
            if name not in state_dict_before:
                noised_state[name] = param_after.clone()
                continue

            before = state_dict_before[name]

            if not torch.is_floating_point(param_after):
                noised_state[name] = param_after.clone()
                continue

            delta = param_after - before
            mask = delta.abs() > threshold

            if not mask.any():
                noised_state[name] = param_after.clone()
                continue

            noise = torch.randn_like(param_after) * sigma
            noised_param = param_after + mask * noise
            noised_state[name] = noised_param

    return noised_state
