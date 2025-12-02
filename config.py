import torch

# Federated Learning Setup
NUM_CLIENTS = 10
NUM_ROUNDS = 10
LOCAL_EPOCHS = 1
BATCH_SIZE = 128
LR = 0.001
NOISE_MECH = "ARN"  # options: "ARN", "DP_GAUSS", "DP_LAPLACE"
MODEL_SAVE_DIR = "saved_models/"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# Dataset
DATA_ROOT = "data/"
PROGRESSIVE_SPLIT = True

"""""
------ ARN Mechanism ------
"""""

# Privacy level -> (1-5) [1 is highest privacy]
PRIVACY_LEVEL = 3


# Threshold parameters
T_MIN = 0.001
T_MAX = 0.05


# Gaussian noise parameters
SIGMA_MIN = 0.0
SIGMA_MAX = 0.05

# Differential Privacy parameters
DP_EPSILON = 3.0        # privacy budget
DP_DELTA   = 1e-3       # only for Gaussian
DP_SENSITIVITY = 1e-2   # L2 sensitivity bound

