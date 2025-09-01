import torch

# requires_grad tracks gradients
x = torch.tensor([2.0], requires_grad=True)
y = x**2 + 3*x

print("y =", y)

# backward computes dy/dx
y.backward()
print("dy/dx =", x.grad)
