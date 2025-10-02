# Federated/config.py
import sys
sys.dont_write_bytecode = True

class FederatedConfig:
    def __init__(self):
        print("Federated Learning Configuration")
        print("-" * 40)
        
        # Defaults (robust for non-interactive runs)
        try:
            self.clientNum = int(input("Number of clients (default 5): ") or 5)
            self.trainingRounds = int(input("Training rounds (default 10): ") or 10)
        except Exception:
            self.clientNum = 5
            self.trainingRounds = 10

        # Add 'secure-aggregation' to available schemes
        valid_schemes = ['none', 'laplace', 'gaussian', 'secure-aggregation']
        try:
            privacy_input = input(f"Privacy scheme ({'/'.join(valid_schemes)}) [none]: ").lower() or 'none'
        except Exception:
            privacy_input = 'none'
        self.privacy_scheme = privacy_input if privacy_input in valid_schemes else 'none'

        # Privacy params (only used for DP schemes)
        if self.privacy_scheme in ['laplace', 'gaussian']:
            try:
                self.epsilon = float(input("Privacy budget epsilon (default 1.0): ") or 1.0)
            except Exception:
                self.epsilon = 1.0
            try:
                self.sensitivity = float(input("Sensitivity (default 0.1): ") or 0.1)
            except Exception:
                self.sensitivity = 0.1
            self.delta = 1e-5 if self.privacy_scheme == 'gaussian' else None
        else:
            # for secure-aggregation and none, DP params are unused but set defaults
            self.epsilon = 1.0
            self.sensitivity = 0.1
            self.delta = None

        print(f"\nUsing {self.clientNum} clients for {self.trainingRounds} rounds")
        print(f"Privacy: {self.privacy_scheme}")
        print("-" * 40)
