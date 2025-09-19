import sys
sys.dont_write_bytecode = True

import matplotlib.pyplot as plt

def plot_accuracy_vs_rounds(round_accuracies, training_rounds):
    """
    Plot model accuracy vs rounds with simple styling.
    """
    rounds = range(1, training_rounds + 1)
    
    plt.figure(figsize=(8, 6))
    plt.plot(rounds, round_accuracies, 'b-o')
    plt.title('Model Accuracy vs Training Rounds')
    plt.xlabel('Round')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.ylim(0, 1)
    
    # Print final accuracy
    print(f'Final Accuracy: {round_accuracies[-1]:.4f}')
    
    plt.show()

def plot_fl_vs_ml_comparison(fl_accuracies, ml_accuracies, fl_times, ml_times, training_rounds):
    """
    Create a simple comparison plot for FL vs ML.
    """
    rounds = range(1, training_rounds + 1)
    
    # Create two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Accuracy Comparison
    ax1.plot(rounds, fl_accuracies, 'b-o', label='Federated Learning')
    ax1.plot(rounds, ml_accuracies, 'r-s', label='Centralized ML')
    ax1.set_title('Accuracy Comparison')
    ax1.set_xlabel('Training Round')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    ax1.set_ylim(0, 1)
    
    # Plot 2: Training Time Comparison
    ax2.plot(rounds, fl_times, 'b-o', label='Federated Learning')
    ax2.plot(rounds, ml_times, 'r-s', label='Centralized ML')
    ax2.set_title('Training Time Comparison')
    ax2.set_xlabel('Training Round')
    ax2.set_ylabel('Time per Round (seconds)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Calculate simple statistics
    total_fl_time = sum(fl_times)
    total_ml_time = sum(ml_times)
    avg_fl_time = sum(fl_times) / len(fl_times)
    avg_ml_time = sum(ml_times) / len(ml_times)
    time_overhead = ((total_fl_time/total_ml_time - 1) * 100)
    
    # Print comparison summary
    print("\n" + "="*50)
    print("COMPARISON SUMMARY")
    print("="*50)
    print(f"Training Rounds: {training_rounds}")
    print(f"\nAccuracy Results:")
    print(f"  Federated Learning: {fl_accuracies[-1]:.4f}")
    print(f"  Centralized ML:     {ml_accuracies[-1]:.4f}")
    print(f"  Accuracy Difference: {fl_accuracies[-1] - ml_accuracies[-1]:+.4f}")
    print(f"\nTime Performance:")
    print(f"  FL Total Time:     {total_fl_time:.1f} seconds")
    print(f"  ML Total Time:     {total_ml_time:.1f} seconds")
    print(f"  FL Avg per Round:  {avg_fl_time:.1f} seconds")
    print(f"  ML Avg per Round:  {avg_ml_time:.1f} seconds")
    print(f"  Time Overhead:     {time_overhead:+.1f}%")
    print("="*50)
    
    return fig, (ax1, ax2)