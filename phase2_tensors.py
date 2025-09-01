import torch

# create tensors
a = torch.zeros((2,3))
b = torch.ones((2,3))
c = torch.rand((2,3))

print(a)
print(b)
print(c)

# reshape
d = torch.arange(12).reshape(3,4)
print(d)

# indexing
print(d[0, 2])

# broadcasting
x = torch.tensor([[1],[2],[3]])
y = torch.tensor([10,20,30])
print(x + y)
