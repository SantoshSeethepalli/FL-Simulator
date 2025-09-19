import sys
sys.dont_write_bytecode = True

import time
from copy import deepcopy
from threading import Thread, Lock
import torch
import numpy as np
from dataset import dataset_loader
from model.layers import CNN
from model.train_test import test, train
from Federated.config import FederatedConfig
from Federated.privacy import apply_privacy
from Federated.plotting import plot_accuracy_vs_rounds, plot_fl_vs_ml_comparison  # Updated import

client_models_lock = Lock()
client_models_results = []

def client_training_threaded(server_model, client_dataset, client_id, privacy_scheme, epsilon, sensitivity, delta):

    print(f"Starting training for Client {client_id}")
    
    train_loader = dataset_loader.get_dataloader(client_dataset, batch_size=32, shuffle=True)
    client_model = deepcopy(server_model)
    trained_model = train(client_model, train_loader, client_id=client_id)
    
    # Apply privacy if needed
    if privacy_scheme != 'none':
        with torch.no_grad():
            for server_param, trained_param in zip(server_model.parameters(), trained_model.parameters()):
                update = trained_param.data - server_param.data
                if update.numel() > 0:
                    update_flat = update.flatten().numpy()
                    private_update = apply_privacy(
                        update_flat,
                        scheme=privacy_scheme,
                        epsilon=epsilon,
                        sensitivity=sensitivity,
                        delta=delta
                    )
                    private_update = torch.tensor(private_update.reshape(update.shape), dtype=update.dtype)
                    trained_param.data = server_param.data + private_update
    
    # Thread-safe result collection
    with client_models_lock:
        client_models_results.append({
            'client_id': client_id,
            'model': trained_model
        })
    
    print(f"Completed training for Client {client_id}")
    return trained_model

def federated_average(models):
    """Simple federated averaging"""
    averaged_model = deepcopy(models[0])
    
    with torch.no_grad():
        # Initialize with zeros
        for param in averaged_model.parameters():
            param.data.zero_()
        
        # Average all models
        for model in models:
            for avg_param, model_param in zip(averaged_model.parameters(), model.parameters()):
                avg_param.data += model_param.data / len(models)
    
    return averaged_model

def run_federated_learning(config):

    print("\n Federated Learning   ")
    
    # Load datasets
    train_set = dataset_loader.load_dataset(isTrainDataset=True)
    test_set = dataset_loader.load_dataset(isTrainDataset=False)
    
    # Split data for clients
    client_datasets = dataset_loader.split_client_datasets(
        train_set, config.clientNum, config.trainingRounds
    )
    
    test_loader = dataset_loader.get_dataloader(test_set)
    
    # Initialize server model
    server_model = CNN()
    accuracies = []
    round_times = []  # Track time per round
    
    for round_num in range(config.trainingRounds):
        round_start_time = time.time()  # Track round start time
        print(f"\n--- Round {round_num + 1}/{config.trainingRounds} ---")
        
        # Clear previous round results
        global client_models_results
        client_models_results = []
        
        # Create and start threads for all clients
        threads = []
        print(f"Starting {config.clientNum} client threads...")
        for client_id in range(config.clientNum):
            client_dataset = client_datasets[client_id][round_num]
            thread = Thread(
                target=client_training_threaded,
                args=(
                    server_model, 
                    client_dataset, 
                    client_id,
                    config.privacy_scheme,
                    config.epsilon,
                    config.sensitivity, 
                    config.delta
                )
            )
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # Sort client models by client_id to ensure consistent ordering
        client_models_results.sort(key=lambda x: x['client_id'])
        client_models = [result['model'] for result in client_models_results]
        
        print(f"All {len(client_models)} clients completed training")
        
        # Aggregate models
        server_model = federated_average(client_models)
        
        # Test accuracy
        accuracy = test(server_model, test_loader)
        accuracies.append(accuracy)
        
        # Track round time
        round_time = time.time() - round_start_time
        round_times.append(round_time)
        
        print(f"Round {round_num + 1} Accuracy: {accuracy:.4f} Time: {round_time:.2f}s")
    
    print(f"\nFinal Accuracy: {accuracies[-1]:.4f}")
    return accuracies, round_times

def run_centralized_learning(config):

    print("\n Centralized Learning ")
    
    # Load datasets
    train_set = dataset_loader.load_dataset(isTrainDataset=True)
    test_set = dataset_loader.load_dataset(isTrainDataset=False)
    
    train_loader = dataset_loader.get_dataloader(train_set)
    test_loader = dataset_loader.get_dataloader(test_set)
    
    # Initialize model
    model = CNN()
    accuracies = []
    round_times = []  # Track time per round
    
    for round_num in range(config.trainingRounds):
        round_start_time = time.time()  # Track round start time
        print(f"\n--- Round {round_num + 1}/{config.trainingRounds} ---")
        
        # Train model
        model = train(model, train_loader)
        
        # Test accuracy
        accuracy = test(model, test_loader)
        accuracies.append(accuracy)
        
        # Track round time
        round_time = time.time() - round_start_time
        round_times.append(round_time)
        
        print(f"Round {round_num + 1} Accuracy: {accuracy:.4f} Time: {round_time:.2f}s")
    
    print(f"\nFinal Accuracy: {accuracies[-1]:.4f}")
    return accuracies, round_times

def main():
    """Main function"""
    config = FederatedConfig()
    
    print("\nStarting federated learning training...")
    start_time = time.time()
    
    # Run federated learning (multithreaded)
    fl_accuracies, fl_round_times = run_federated_learning(config)
    fl_time = time.time() - start_time
    
    # Ask user if they want to run traditional ML for comparison
    print(f"\nFederated Learning completed in {fl_time:.2f} seconds")
    print(f"Final FL Accuracy: {fl_accuracies[-1]:.4f}")
    
    # Plot FL results
    print("\nGenerating Federated Learning plots...")
    plot_accuracy_vs_rounds(fl_accuracies, config.trainingRounds)
    
    run_ml = input("\nStart centralized ML for comparison? (y/n): ").strip().lower()
    
    if run_ml in ['y', 'yes']:
        ml_start_time = time.time()
        ml_accuracies, ml_round_times = run_centralized_learning(config)
        ml_time = time.time() - ml_start_time
        
        # Print comparison results
        print("\n" + "="*60)
        print("COMPARISON RESULTS")
        print("="*60)
        print(f"Federated Learning:")
        print(f"  - Final Accuracy: {fl_accuracies[-1]:.4f}")
        print(f"  - Total Training Time: {fl_time:.2f} seconds")
        print(f"  - Average Round Time: {np.mean(fl_round_times):.2f} seconds")
        print(f"Centralized Learning:")
        print(f"  - Final Accuracy: {ml_accuracies[-1]:.4f}")
        print(f"  - Total Training Time: {ml_time:.2f} seconds")
        print(f"  - Average Round Time: {np.mean(ml_round_times):.2f} seconds")
        print(f"Total Time: {fl_time + ml_time:.2f} seconds")
        print("="*60)
        
        # Generate comparison plots
        print("\nGenerating comparison plots...")
        plot_fl_vs_ml_comparison(  # Updated function name
            fl_accuracies, 
            ml_accuracies, 
            fl_round_times, 
            ml_round_times, 
            config.trainingRounds
        )
        
        # Additional analysis
        print("\nPerformance Analysis:")
        acc_diff = fl_accuracies[-1] - ml_accuracies[-1]
        time_diff = fl_time - ml_time
        print(f"Accuracy Difference (FL - Centralized): {acc_diff:+.4f}")
        print(f"Time Difference (FL - Centralized): {time_diff:+.2f} seconds")
        
        if acc_diff > 0:
            print("✓ Federated Learning achieved higher accuracy")
        else:
            print("✗ Centralized Learning achieved higher accuracy")
            
        if time_diff > 0:
            print("⚠ Federated Learning took longer (expected due to coordination overhead)")
        else:
            print("✓ Federated Learning was faster")
            
    else:
        print("\n" + "="*50)
        print("FINAL RESULTS")
        print("="*50)
        print(f"Federated Learning Final Accuracy: {fl_accuracies[-1]:.4f}")
        print(f"Training Time: {fl_time:.2f} seconds")
        print(f"Average Round Time: {np.mean(fl_round_times):.2f} seconds")
        print("="*50)

if __name__ == "__main__":
    main()
