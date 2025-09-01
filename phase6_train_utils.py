import torch
import torch.nn as nn
import torch.optim as optim

# toy data
x = torch.randn(100, 1)
y = 3*x + 2 + 0.1*torch.randn(100,1)

# model
model = nn.Linear(1,1)
loss_fn = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

# train
for epoch in range(5):
    y_pred = model(x)
    loss = loss_fn(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch}, Loss: {loss.item()}")
