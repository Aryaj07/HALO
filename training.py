# =========================================================
#  AGILE (Attack Graph & Intelligence Logic Engine)
#  Phase 1: Autoencoder-based Anomaly Detection
#  Dataset: CICIDS2017
# =========================================================

# --- 1. Imports & Setup ----------------------------------
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# --- 2. Load Dataset -------------------------------------
# Adjust path to where you extracted CICIDS2017 CSV files.
# Start with a single file to test (e.g., Friday working hours).
file_path = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

df = pd.read_csv(file_path)
print("Original shape:", df.shape)

# --- 3. Clean Columns ------------------------------------
# Drop identifiers and non-numeric columns
drop_cols = ['Flow ID', 'Source IP', 'Destination IP', 'Timestamp', 'Label']
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

# Replace infinities and NaNs
df = df.replace([np.inf, -np.inf], np.nan).dropna()

# --- 4. Separate Benign Flows for Training ---------------
# If Label exists, filter only benign traffic
if 'Label' in df.columns:
    benign_df = df[df['Label'].str.contains('BENIGN', case=False, na=False)]
else:
    benign_df = df  # fallback

benign_df = benign_df.select_dtypes(include=[np.number])
print("Benign samples:", len(benign_df))

# --- 5. Normalize Features -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(benign_df.values)
print("Feature vector shape:", X_scaled.shape)

# --- 6. Torch Dataset ------------------------------------
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
dataset = TensorDataset(X_tensor)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

# --- 7. Define Autoencoder -------------------------------
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 32), nn.ReLU(),
            nn.Linear(32, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out

# --- 8. Initialize Model ---------------------------------
input_dim = X_tensor.shape[1]
model = Autoencoder(input_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# --- 9. Train --------------------------------------------
EPOCHS = 25
losses = []

for epoch in range(EPOCHS):
    total_loss = 0
    for batch in dataloader:
        x = batch[0]
        optimizer.zero_grad()
        recon = model(x)
        loss = loss_fn(recon, x)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(dataloader)
    losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.6f}")

# --- 10. Plot Training Loss ------------------------------
plt.figure(figsize=(6,4))
plt.plot(losses, label="Reconstruction Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Autoencoder Training Curve")
plt.legend()
plt.show()

# --- 11. Save Trained Model -------------------------------
torch.save(model.state_dict(), "autoencoder_trained.pt")

# Export TorchScript version for NanoPi / Edge Deployment
example = torch.randn(1, input_dim)
traced = torch.jit.trace(model, example)
traced.save("autoencoder_jit.pt")
print("✅ Model saved as 'autoencoder_trained.pt' and 'autoencoder_jit.pt'")

# --- 12. Validate on Mixed Traffic ------------------------
# Load another CSV containing mixed benign + attack samples
test_path = "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
df_test = pd.read_csv(test_path)
df_test = df_test.replace([np.inf, -np.inf], np.nan).dropna()

labels = df_test['Label'].values
X_test = df_test.drop(columns=['Flow ID', 'Source IP', 'Destination IP', 'Timestamp', 'Label'], errors='ignore')
X_test = X_test.select_dtypes(include=[np.number])
X_test = scaler.transform(X_test)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

model.eval()
with torch.no_grad():
    recon = model(X_test_tensor)
    errors = ((X_test_tensor - recon)**2).mean(dim=1).numpy()

threshold = np.percentile(errors, 95)
preds = (errors > threshold).astype(int)

print(f"Dynamic Threshold: {threshold:.5f}")
print(f"Anomalies Detected: {preds.sum()} / {len(preds)}")

# --- 13. Visualize Error Distribution ---------------------
plt.figure(figsize=(6,4))
plt.hist(errors, bins=50, color='skyblue')
plt.axvline(threshold, color='red', linestyle='--', label='Threshold')
plt.title("Reconstruction Error Distribution")
plt.xlabel("Error")
plt.ylabel("Count")
plt.legend()
plt.show()
