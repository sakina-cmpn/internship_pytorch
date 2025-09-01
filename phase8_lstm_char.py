import torch
import torch.nn as nn

# dummy input (batch=2, seq=5, features=3)
x = torch.randn(2,5,3)

# simple LSTM
lstm = nn.LSTM(input_size=3, hidden_size=4, batch_first=True)
output, (h,c) = lstm(x)

print("Output shape:", output.shape)  # (2,5,4)
print("Hidden shape:", h.shape)       # (1,2,4)
