# FL-Simulator - Simplified Federated Learning

A clean, simple implementation of federated learning for medical image classification.

## Structure

```
FL-Simulator/
├── federated.py              # Main federated learning logic
├── model/
│   ├── layers.py             # Simple CNN model
│   └── train_test.py         # Training and testing functions
├── dataset/
│   ├── dataset_loader.py     # Data loading and splitting
│   └── data/                 # PathMNIST dataset (auto-downloaded)
└── Federated/
    ├── config.py             # Configuration management
    └── privacy.py            # Differential privacy mechanisms
```

## Features

- **Simple CNN Architecture**: 3-layer CNN optimized for PathMNIST
- **Multithreaded Federated Learning**: Parallel client training for efficiency
- **Privacy Support**: Basic Laplace and Gaussian differential privacy
- **Easy Configuration**: Sensible defaults with minimal user input
- **Optional Traditional ML**: User can choose to run centralized learning for comparison

## Usage

1. Install dependencies:
   ```bash
   pip install torch torchvision medmnist numpy
   ```

2. Run the simulation:
   ```bash
   python federated.py
   ```

3. Follow the prompts for configuration:
   - Number of clients (default: 5)
   - Training rounds (default: 10)
   - Privacy scheme (none/laplace/gaussian)
   - After FL completes, option to run traditional ML for comparison

## Key Features

- **Multithreaded Client Training**: All clients train in parallel for faster execution
- **Simplified Model**: Basic CNN without complex residual connections
- **Minimal Configuration**: Fewer parameters with good defaults
- **Streamlined Privacy**: Single file implementation
- **User Choice**: Optional traditional ML comparison after FL completes
- **Thread-Safe**: Proper synchronization for parallel client training
- **Simple Data Distribution**: Clear, understandable client data splitting

The code focuses on core federated learning concepts with efficient parallel execution.