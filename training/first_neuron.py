import torch
from torch import nn
import time

# Make the experiment reproducible
torch.manual_seed(42)

# Use the NVIDIA GPU
device = torch.device("cuda")

# Training examples
x = torch.tensor([
    [1.0], [2.0], [3.0], [4.0], [5.0]
], device=device)

y = torch.tensor([
    [3.0], [5.0], [7.0], [9.0], [11.0]
], device=device)

# Create our artificial neuron
model = nn.Linear(1, 1).to(device)

# Define how to measure errors
loss_function = nn.MSELoss()

# Define how to improve predictions
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.03
)

test_input = torch.tensor([[10.0]], device=device)

print("=" * 75)
print("PPE DETECTOR - FIRST NEURAL NETWORK EXPERIMENT")
print("=" * 75)

print("GPU:", torch.cuda.get_device_name(0))
print("Initial weight:", model.weight.item())
print("Initial bias:", model.bias.item())

print("\nTRAINING STARTED\n")

for epoch in range(500):

    # Clear previous gradients
    optimizer.zero_grad()

    # Make predictions
    prediction = model(x)

    # Measure the error
    loss = loss_function(prediction, y)

    # Calculate how to reduce the error
    loss.backward()

    # Adjust weight and bias
    optimizer.step()

    # Display learning progress
    if (epoch + 1) % 25 == 0:

        with torch.no_grad():

            current_loss = loss_function(model(x), y).item()
            weight = model.weight.item()
            bias = model.bias.item()
            test_prediction = model(test_input).item()

            print(
                f"Epoch {epoch + 1:03d}/500 | "
                f"Loss: {current_loss:.6f} | "
                f"Weight: {weight:.4f} | "
                f"Bias: {bias:.4f} | "
                f"Prediction: {test_prediction:.4f}",
                flush=True
            )

        time.sleep(0.5)

print("\n" + "=" * 75)
print("TRAINING COMPLETE")
print("=" * 75)

print("Learned weight:", model.weight.item())
print("Learned bias:", model.bias.item())

with torch.no_grad():
    print("Prediction for input 10:", model(test_input).item())

print("Expected answer: 21")

