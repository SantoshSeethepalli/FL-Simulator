import torch
from copy import deepcopy
from config import DEVICE

class FedAvgAggregator:
    def __init__(self, model_fn):
        self.model_fn = model_fn
        self.global_model = self.model_fn().to(DEVICE)

    def aggregate(self, client_updates):
        """
        client_updates: list of state_dicts from clients
        """
        new_state = deepcopy(self.global_model.state_dict())

        for key in new_state:
            tensors = [update[key] for update in client_updates if key in update]
            stacked = torch.stack(tensors, dim=0)
            
            # Only average floating point tensors (weights, biases)
            # For integer tensors (like num_batches_tracked), just take the first one
            if stacked.dtype in [torch.float32, torch.float64, torch.float16]:
                new_state[key] = torch.mean(stacked, dim=0)
            else:
                new_state[key] = tensors[0]

        self.global_model.load_state_dict(new_state)
        self.global_model.to(DEVICE)

    def get_global_weights(self):
        return self.global_model.state_dict()
