# Federated/privacy.py
import sys
sys.dont_write_bytecode = True
import numpy as np

def apply_privacy(value, scheme='none', epsilon=1.0, sensitivity=1.0, delta=None):
    """Simple privacy mechanism for DP schemes. value is a numpy array."""
    if scheme == 'none' or scheme is None:
        return value
    elif scheme == 'laplace':
        scale = sensitivity / epsilon
        noise = np.random.laplace(0, scale, size=value.shape)
        return value + noise
    elif scheme == 'gaussian':
        if delta is None:
            raise ValueError("delta must be provided for gaussian mechanism")
        scale = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
        noise = np.random.normal(0, scale, size=value.shape)
        return value + noise
    else:
        # fallback/unrecognized
        print(f"Unknown privacy scheme (apply_privacy): {scheme}")
        return value


# --------------------------
# Secure aggregation helpers
# --------------------------
# Approach:
# - For each pair (i, j) with i < j, define a deterministic pseudorandom mask vector r_{i,j}
#   derived from seed = f(round_num, i, j).
# - Client i adds r_{i,j} to its update; client j subtracts r_{i,j}. All other clients ignore.
# - Server sums masked updates across clients; pairwise masks cancel out, leaving sum of true updates.
#
# This is a simulation-friendly, library-free secure aggregation that relies on deterministic
# mask derivation so no actual mask exchange is required. In real networks you'd exchange keys.

def _pair_seed(round_num: int, i: int, j: int) -> int:
    """Create a deterministic integer seed for a pair (i,j) at round round_num."""
    a = min(i, j)
    b = max(i, j)
    # mix values to produce a seed; keep it within 32-bit range
    seed = ((round_num + 1) * 1_000_000) ^ (a * 1009) ^ (b * 9176)
    seed = int(seed) & 0xffffffff
    return seed

def _pairwise_mask_vector(round_num: int, i: int, j: int, vec_length: int, mask_std=1.0):
    """
    Deterministically generate the pairwise mask vector r_{i,j} of length vec_length.
    mask_std controls the standard deviation of mask values.
    """
    seed = _pair_seed(round_num, i, j)
    rng = np.random.RandomState(seed)
    # generate Gaussian mask; zero-mean
    return rng.normal(loc=0.0, scale=mask_std, size=(vec_length,)).astype(np.float64)

def secure_aggregate_mask_client(full_update: np.ndarray, client_id: int, client_num: int, round_num: int, mask_std=1.0) -> np.ndarray:
    """
    Given a flattened update vector full_update, return the masked vector the client should send.
    The mask is formed by summing pairwise masks r_{min,max}, where sign depends on whether
    this client is the min or max of the pair.
    """
    vec_length = full_update.size
    masked = full_update.astype(np.float64).copy()

    # Build mask contribution -- deterministic per pair
    for other in range(client_num):
        if other == client_id:
            continue
        a, b = (client_id, other) if client_id < other else (other, client_id)
        r = _pairwise_mask_vector(round_num, a, b, vec_length, mask_std=mask_std)
        # client with smaller index adds, larger index subtracts
        if client_id == a:
            masked = masked + r
        else:
            masked = masked - r

    return masked

def server_unmask_and_average(masked_updates: list, client_num: int) -> np.ndarray:
    """
    Given a list of masked flattened updates (numpy arrays), sum them and divide by client_num.
    Pairwise masks cancel (assuming deterministic mask generation), so this returns the average update.
    """
    if not masked_updates:
        raise ValueError("No updates to aggregate")
    total = np.zeros_like(masked_updates[0], dtype=np.float64)
    for u in masked_updates:
        total += u
    avg = total / float(client_num)
    return avg
