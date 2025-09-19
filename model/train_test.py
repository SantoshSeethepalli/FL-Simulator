import sys
sys.dont_write_bytecode = True

import torch
import torch.nn as nn
from torch import optim

def train(model, train_dataset, client_id=None):

    epochs = 5
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.NLLLoss()

    if client_id is not None:
        print(f"Training Client {client_id}")
    else:
        print("Training...")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0

        for input, target in train_dataset:
            optimizer.zero_grad()
            output = model(input)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

        epoch_loss /= len(train_dataset)
        train_acc = correct / total
        
        print(f"Epoch {epoch+1}/{epochs} Loss: {epoch_loss:.4f} Acc: {train_acc:.4f}")
    
    return model

def test(model, test_dataset):
    """Simple test function"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for input, target in test_dataset:
            output = model(input)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    return correct / total
