import sys
sys.dont_write_bytecode = True

import json
import time
from copy import deepcopy
from threading import Thread, Lock
import torch
from dataset import dataset_loader
from model.layers import CNN
from model.train_test import test, train
from Federated.config import FederatedConfig
from Federated.privacy import apply_privacy
from Federated import plotting

clientModels = []
clientModelsLock = Lock()

n_classes = 9  # e.g., PathMNIST has 9 classes

def clientTraining(serverModel, clientDatasets, client, round, epsilon, sensitivity, privacy_scheme, delta=None):
    global clientModels
    start_time = time.time()
    
    clientTrainingSet = clientDatasets[client][round]
    trainLoader = dataset_loader.get_dataloader(clientTrainingSet)
    clientModel = deepcopy(serverModel)
    trainedClientModel = train(clientModel, trainLoader, client_id=client)

    # Apply differential privacy to model updates
    with torch.no_grad():
        for server_param, trained_param in zip(serverModel.parameters(), trainedClientModel.parameters()):
            # Compute gradient update
            update = trained_param.data - server_param.data
            
            # Apply privacy mechanism with clipping and noise
            if privacy_scheme != 'none':
                private_update = apply_privacy(
                    update.numpy(),
                    scheme=privacy_scheme,
                    epsilon=epsilon,
                    sensitivity=sensitivity,
                    delta=delta
                )
                update = torch.tensor(private_update, dtype=update.dtype)
            
            # Apply the private update
            trained_param.data = server_param.data + update

    training_time = time.time() - start_time

    clientModelsLock.acquire()
    clientModels.append({
        'model': trainedClientModel,
        'time': training_time,
        'client_id': client
    })
    clientModelsLock.release()

def fedAvg(models):
    averagedModel = deepcopy(models[0])
    with torch.no_grad():
        for model in models[1:]:
            for param1, param2 in zip(averagedModel.parameters(), model.parameters()):
                param1.data += param2.data.to(param1.dtype) 
        for param in averagedModel.parameters():
            param.data /= len(models)
            param.data = param.data.float()
    return averagedModel

def run_fl_training(trainSet, valSet, testSet, config, results):
    """Thread function to run FL training"""
    valLoader = dataset_loader.get_dataloader(valSet)
    testLoader = dataset_loader.get_dataloader(testSet)
    clientDatasets = dataset_loader.split_client_datasets(
        trainSet, config.clientNum, config.trainingRounds
    )
    
    fl_accuracies = []
    fl_times = []
    best_acc = 0
    best_model = None
    
    serverModel = CNN()
    for round in range(config.trainingRounds):
        round_start_time = time.time()
        print(f"\nFL Round {round+1}/{config.trainingRounds}")

        clientModels.clear()
        clientThreads = []
        for client in range(config.clientNum):
            t = Thread(
                target=clientTraining,
                args=(serverModel, clientDatasets, client, round,
                      config.epsilon, config.sensitivity, 
                      config.privacy_scheme, config.delta)
            )
            t.start()
            clientThreads.append(t)

        for t in clientThreads:
            t.join()
            
        models = [c['model'] for c in clientModels]
        serverModel = fedAvg(models)
        
        # Validation accuracy for model selection
        valAcc = test(serverModel, valLoader)
        if valAcc > best_acc:
            best_acc = valAcc
            best_model = deepcopy(serverModel)
            
        # Test accuracy for reporting
        testAcc = test(serverModel, testLoader)
        fl_accuracies.append(testAcc)
        
        round_time = time.time() - round_start_time
        fl_times.append(round_time)
        print(f"FL Round Val Accuracy: {valAcc:.4f}")
        print(f"FL Round Test Accuracy: {testAcc:.4f}")

    final_test_acc = test(best_model, testLoader)
    print(f"Final FL Test Accuracy: {final_test_acc:.4f}")
    results['fl'] = (fl_accuracies, fl_times)

def run_ml_training(trainSet, valSet, testSet, config, results):
    """Thread function to run ML training"""
    ml_accuracies, ml_times = local_ml_training(
        trainSet, 
        valSet,
        testSet, 
        config,
        epsilon=config.epsilon,
        sensitivity=config.sensitivity,
        privacy_scheme=config.privacy_scheme,
        delta=config.delta
    )
    results['ml'] = (ml_accuracies, ml_times)

def federated():
    global clientModels
    config = FederatedConfig()
    
    # Load datasets
    trainSet = dataset_loader.load_dataset(isTrainDataset=True)
    testSet = dataset_loader.load_dataset(isTrainDataset=False)

    results = {}

    fl_thread = Thread(target=run_fl_training, 
                      args=(trainSet, trainSet, testSet, config, results))  # trainSet used as valSet
    ml_thread = Thread(target=run_ml_training, 
                      args=(trainSet, trainSet, testSet, config, results))  # trainSet used as valSet

    print("\nStarting parallel FL and ML training...")
    fl_thread.start()
    ml_thread.start()

    fl_thread.join()
    ml_thread.join()

    try:
        fl_accuracies, fl_times = results['fl']
        ml_accuracies, ml_times = results['ml']
        plotting.plot_fl_vs_ml_comparison(fl_accuracies, ml_accuracies, 
                                        fl_times, ml_times, config.trainingRounds)
    except KeyError as e:
        print(f"Error: Missing results from {'FL' if 'fl' not in results else 'ML'} training")
        return

def local_ml_training(trainSet, valSet, testSet, config, epsilon=1.0, sensitivity=1.0, privacy_scheme='none', delta=None):
    """Run local ML training without federation for comparison, with optional privacy"""
    print("\nStarting Local ML Training...")
    
    trainLoader = dataset_loader.get_dataloader(trainSet)
    valLoader = dataset_loader.get_dataloader(valSet)
    testLoader = dataset_loader.get_dataloader(testSet)
    
    local_accuracies = []
    local_times = []
    model = CNN()
    best_acc = 0
    best_model = None
    
    for round in range(config.trainingRounds):
        start_time = time.time()
        print(f"\nLocal ML Round {round+1}/{config.trainingRounds}")
        
        # Train with validation
        model = train(model, trainLoader, valLoader)
        
        # Apply privacy to model parameters if needed
        if privacy_scheme != 'none':
            with torch.no_grad():
                for param in model.parameters():
                    privatized = apply_privacy(param.data.numpy(), scheme=privacy_scheme, epsilon=epsilon, sensitivity=sensitivity, delta=delta)
                    param.data = torch.tensor(privatized, dtype=param.data.dtype)
        
        # Validation for model selection
        valAcc = test(model, valLoader)
        if valAcc > best_acc:
            best_acc = valAcc
            best_model = deepcopy(model)
            
        # Test accuracy for reporting
        testAcc = test(model, testLoader)
        local_accuracies.append(testAcc)
        
        round_time = time.time() - start_time
        local_times.append(round_time)
        print(f"Round Val Accuracy: {valAcc:.4f}")
        print(f"Round Test Accuracy: {testAcc:.4f}")
        
    final_test_acc = test(best_model, testLoader)
    print(f"Final Local ML Test Accuracy: {final_test_acc:.4f}")
    return local_accuracies, local_times

if __name__ == "__main__":
    federated()