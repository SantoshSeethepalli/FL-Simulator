import torch

# Federated Learning Setup
NUM_CLIENTS = 20
NUM_ROUNDS = 10
LOCAL_EPOCHS = 5
BATCH_SIZE = 128
LR = 0.005
NOISE_MECH = "DP_LAPLACE"  # options: "ARN", "DP_GAUSS", "DP_LAPLACE"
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
T_MIN = 0.005
T_MAX = 0.02


# Gaussian noise parameters
SIGMA_MIN = 0.02
SIGMA_MAX = 0.05

# Differential Privacy parameters
DP_EPSILON = 5.0        # privacy budget
DP_DELTA   = 1e-3       # only for Gaussian
DP_SENSITIVITY = 1e-4   # L2 sensitivity bound

