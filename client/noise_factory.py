from config import NOISE_MECH
from client.arn import apply_arn
from client.dp_noise import apply_dp_gaussian, apply_dp_laplace


def get_noise_function():
    if NOISE_MECH == "ARN":
        return apply_arn
    elif NOISE_MECH == "DP_GAUSS":
        return apply_dp_gaussian
    elif NOISE_MECH == "DP_LAPLACE":
        return apply_dp_laplace
    else:
        return apply_arn
