import sys
sys.dont_write_bytecode = True

class FederatedConfig:
    def __init__(self):
        print("Federated Learning Configuration")
        print("-" * 40)
        
        # Simple configuration with reasonable defaults
        self.clientNum = int(input("Number of clients (default 5): ") or 5)
        self.trainingRounds = int(input("Training rounds (default 10): ") or 10)
        
        # Simple privacy choice
        privacy_input = input("Privacy scheme (none/laplace/gaussian) [none]: ").lower()
        self.privacy_scheme = privacy_input if privacy_input in ['laplace', 'gaussian'] else 'none'
        
        # Set privacy parameters if needed
        if self.privacy_scheme != 'none':
            self.epsilon = float(input("Privacy budget epsilon (default 1.0): ") or 1.0)
            self.sensitivity = float(input("Sensitivity (default 0.1): ") or 0.1)
            self.delta = 1e-5 if self.privacy_scheme == 'gaussian' else None
        else:
            self.epsilon = 1.0
            self.sensitivity = 0.1
            self.delta = None
        
        print(f"\nUsing {self.clientNum} clients for {self.trainingRounds} rounds")
        print(f"Privacy: {self.privacy_scheme}")
        print("-" * 40)