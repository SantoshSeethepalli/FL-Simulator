import time
import torch
import torch.nn as nn
import os
import json
from concurrent.futures import ThreadPoolExecutor

from config import NUM_CLIENTS, NUM_ROUNDS, MODEL_SAVE_DIR, NOISE_MECH, DEVICE
from data.dataset import FLDatasetManager
from server.model import PathMNIST_ResNet18
from server.aggregator import FedAvgAggregator
from client.client import FLClient

def evaluate(global_state_dict, model_fn, test_loader):
    from config import DEVICE

    model = model_fn().to(DEVICE)
    model.load_state_dict(global_state_dict)
    model.to(DEVICE)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for x, y in test_loader:
            x = x.float().to(DEVICE)
            y = y.squeeze().long().to(DEVICE)

            outputs = model(x)
            loss = criterion(outputs, y)

            total_loss += loss.item() * x.size(0)
            preds = outputs.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy

def main():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    dataset_manager = FLDatasetManager()
    aggregator = FedAvgAggregator(PathMNIST_ResNet18)

    clients = [
        FLClient(cid, dataset_manager, PathMNIST_ResNet18)
        for cid in range(NUM_CLIENTS)
    ]

    test_loader = dataset_manager.get_test_loader()

    round_times = []
    round_losses = []
    round_accuracies = []

    for rnd in range(1, NUM_ROUNDS + 1):
        start_time = time.time()

        global_weights = aggregator.get_global_weights()

        updates = []
        with ThreadPoolExecutor(max_workers=NUM_CLIENTS) as executor:
            futures = [
                executor.submit(client.train_one_round, rnd, global_weights)
                for client in clients
            ]
            for f in futures:
                updates.append(f.result())

        aggregator.aggregate(updates)

        loss, acc = evaluate(aggregator.get_global_weights(), PathMNIST_ResNet18, test_loader)
        elapsed = time.time() - start_time

        round_times.append(elapsed)
        round_losses.append(loss)
        round_accuracies.append(acc)

        print(f"Round {rnd} | loss: {loss:.4f} | acc: {acc:.4f} | time: {elapsed:.2f}s")

    final_path = f"{MODEL_SAVE_DIR}/model_{NOISE_MECH}.pth"
    torch.save(aggregator.get_global_weights(), final_path)
    print(f"Model saved to {final_path}")

    metrics_path = f"metrics/{NOISE_MECH}.json"
    os.makedirs("metrics", exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump({
            "loss": round_losses,
            "accuracy": round_accuracies,
            "time": round_times
        }, f)

    print(f"Metrics saved to {metrics_path}")


    print("Training finished")
    print("Loss per round:", round_losses)
    print("Accuracy per round:", round_accuracies)
    print("Time per round (s):", round_times)


if __name__ == "__main__":
    main()
