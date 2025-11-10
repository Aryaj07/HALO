import torch
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load saved model
from models.autoencoder import Autoencoder

input_dim = 78  # adjust to your feature count
model = Autoencoder(input_dim)
state_dict = torch.load("autoencoder_trained.pt", weights_only=True)
model.load_state_dict(state_dict)
model.eval()

# Example: Load a few rows from your dataset
df = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
df = df.replace([float('inf'), -float('inf')], 0).dropna()
df = df.select_dtypes(include=['number'])

# Same preprocessing as before
scaler = StandardScaler()
X = scaler.fit_transform(df)
X_tensor = torch.tensor(X, dtype=torch.float32)

# Run inference
with torch.no_grad():
    recon = model(X_tensor)
    error = ((X_tensor - recon) ** 2).mean(dim=1)
    threshold = error.quantile(0.95)
    print("Threshold:", threshold.item())
    anomalies = (error > threshold)
    print("Detected anomalies:", anomalies.sum().item())

