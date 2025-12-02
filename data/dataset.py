import random
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from medmnist import PathMNIST
from config import NUM_CLIENTS, NUM_ROUNDS, BATCH_SIZE, DATA_ROOT, PROGRESSIVE_SPLIT


class FLDatasetManager:
    def __init__(self):
        # Define transform to convert PIL images to tensors
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        self.dataset = PathMNIST(split="train", root=DATA_ROOT, download=True, transform=transform)
        self.test_dataset = PathMNIST(split="test", root=DATA_ROOT, download=True, transform=transform)

        self.client_indices = self.split_among_clients()
        self.prefix_splits = self.create_prefix_splits()
        self.test_loader = DataLoader(self.test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    def split_among_clients(self):
        """
        Randomly splits full PathMNIST train set across NUM_CLIENTS clients.
        """
        total_indices = list(range(len(self.dataset)))
        random.shuffle(total_indices)

        size_per_client = len(self.dataset) // NUM_CLIENTS
        client_indices = {}

        start = 0
        for cid in range(NUM_CLIENTS):
            end = start + size_per_client
            client_indices[cid] = total_indices[start:end]
            start = end

        return client_indices

    def create_prefix_splits(self):
        """
        For each client k, split its data into NUM_ROUNDS subsets.
        prefix_splits[k][t] gives the list of indices for subsets 0..t.
        """
        prefix_splits = {k: [] for k in range(NUM_CLIENTS)}

        for cid, indices in self.client_indices.items():
            random.shuffle(indices)
            chunks = []
            chunk_size = max(1, len(indices) // NUM_ROUNDS)

            for i in range(NUM_ROUNDS):
                start = i * chunk_size
                end = (i + 1) * chunk_size
                chunks.append(indices[start:end])

            cumulative = []
            for chunk in chunks:
                cumulative += chunk
                prefix_splits[cid].append(list(cumulative))

        return prefix_splits

    def get_client_loader(self, cid, round_number):
        """
        Returns a DataLoader for client cid for round round_number (1-indexed).
        """
        if PROGRESSIVE_SPLIT:
            idxs = self.prefix_splits[cid][round_number - 1]
        else:
            idxs = self.client_indices[cid]

        subset = Subset(self.dataset, idxs)
        loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)
        return loader

    def get_test_loader(self):
        return self.test_loader
