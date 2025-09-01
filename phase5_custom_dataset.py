import torch
from torch.utils.data import Dataset, DataLoader

class MyDataset(Dataset):
    def __init__(self):
        self.data = [i for i in range(10)]
        self.labels = [i % 2 for i in range(10)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

dataset = MyDataset()
loader = DataLoader(dataset, batch_size=2, shuffle=True)

for data, labels in loader:
    print(data, labels)
