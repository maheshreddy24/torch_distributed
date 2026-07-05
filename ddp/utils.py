from torch.utils.data import Dataset
import torch


class MyTrainDataset(Dataset):
    def __init__(self, size):
        self.size = size
        self.data = [
            (torch.rand(20), torch.randint(0, 2, (1,)).item())
            for _ in range(size)
        ]

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.data[idx]