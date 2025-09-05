import sys
sys.dont_write_bytecode = True

import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm
from threading import Lock
from copy import deepcopy

# syncronization
print_lock = Lock()

def train(model, train_dataset, client_id=None):
    epochs = 5
    learningRate = 0.0001  # Reduced from 0.001 to 0.0001 for DP stability
    optimizer = optim.Adam(model.parameters(), lr=learningRate)
    criterion = nn.CrossEntropyLoss()

    with print_lock:
        print(" ")
        if client_id is not None:
            print(f"Training Client {client_id}")
        else:
            print("Training:")

    for epoch in range(epochs):
        model.train()
        epochLoss = 0

        for input, target in train_dataset:
            optimizer.zero_grad()
            output = model(input)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epochLoss += loss.item()

        epochLoss /= len(train_dataset)
        
        # Calculate training accuracy
        train_acc = test(model, train_dataset)
        with print_lock:
            print(f"Client {client_id if client_id is not None else ''} Epoch {epoch} Loss: {epochLoss:.4f} Train Acc: {train_acc:.4f}")

    return model

def test(model, testSet):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for input, target in testSet:
            output = model(input)
            correct += (output.argmax(1) == target).sum().item()
            total += target.size(0)
    return correct / total
