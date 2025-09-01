import torch

# check version and device
print(torch.__version__)
print("CUDA available?", torch.cuda.is_available())

# create a tensor
x = torch.tensor([[1, 2], [3, 4]])
print(x)

# do simple math
y = x * 2 + 1
print(y)
