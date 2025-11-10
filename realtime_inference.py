import torch
import numpy as np

# Load your TorchScript model
model = torch.jit.load("autoencoder_jit.pt")
model.eval()

# Example: single feature vector (random for now)
flow_features = np.random.rand(1, 78).astype(np.float32)
x = torch.tensor(flow_features)

# Inference
with torch.no_grad():
    recon = model(x)
    error = ((x - recon)**2).mean().item()

print("Reconstruction Error:", error)

if error > 0.012869668193161488:  # your threshold
    print("⚠️  Suspicious flow detected!")
else:
    print("✅  Flow appears normal.")
