import torch
from torch import nn, optim
from copy import deepcopy

from config import LOCAL_EPOCHS, LR, DEVICE
from client.utils import set_weights
from client.noise_factory import get_noise_function
from data.dataset import FLDatasetManager


class FLClient:
    def __init__(self, cid: int, dataset_manager: FLDatasetManager, model_fn):
        self.cid = cid
        self.dataset_manager = dataset_manager
        self.model_fn = model_fn

    def train_one_round(self, round_number: int, global_state_dict):
        model = self.model_fn().to(DEVICE)
        set_weights(model, global_state_dict)

        loader = self.dataset_manager.get_client_loader(self.cid, round_number)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LR)

        before = deepcopy(model.state_dict())

        model.train()
        for _ in range(LOCAL_EPOCHS):
            for x, y in loader:
                x = x.float().to(DEVICE)
                y = y.squeeze().long().to(DEVICE)

                optimizer.zero_grad()
                output = model(x)
                loss = criterion(output, y)
                loss.backward()
                optimizer.step()

        after = model.state_dict()
        noise_fn = get_noise_function()
        noised = noise_fn(before, after)
        return noised
