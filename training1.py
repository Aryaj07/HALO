# =========================================================
#  AGILE (Attack Graph & Intelligence Logic Engine)
#  Autoencoder Evaluation Notebook (Improved Version)
#  Measures detection quality on labeled test data
# =========================================================

# --- 1. Imports & Setup ----------------------------------
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

from models.autoencoder import Autoencoder  # assumes models/autoencoder.py exists

# --- 2. Configuration ------------------------------------
TRAIN_FILE = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
TEST_FILE  = "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
MODEL_PATH = "autoencoder_trained.pt"

# --- 3. Utility Function: Data Cleaning -------------------
def clean_cicids(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans CICIDS dataset: removes non-numeric, infinities, NaNs, and clips outliers."""
    df.columns = df.columns.str.strip()  # remove extra spaces in column names
    df = df.select_dtypes(include=[np.number])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df.clip(lower=-1e6, upper=1e6)  # clip extreme outliers
    return df

# --- 4. Load & Prepare Training Data ----------------------
print(f"📂 Loading training file: {TRAIN_FILE}")
df_train = pd.read_csv(TRAIN_FILE)
df_train.columns = df_train.columns.str.strip()

if "Label" not in df_train.columns:
    raise ValueError("Training dataset must contain a 'Label' column.")

benign_df = df_train[df_train["Label"].str.contains("BENIGN", case=False, na=False)]
benign_df = clean_cicids(benign_df)

scaler = StandardScaler()
X_train = scaler.fit_transform(benign_df)
input_dim = X_train.shape[1]
print(f"✅ Cleaned training data shape: {X_train.shape}")

# --- 5. Load Trained Model -------------------------------
print(f"📦 Loading model: {MODEL_PATH}")
model = Autoencoder(input_dim)

# Load weights safely depending on PyTorch version
try:
    state_dict = torch.load(MODEL_PATH, weights_only=True)
except TypeError:
    state_dict = torch.load(MODEL_PATH)
model.load_state_dict(state_dict)
model.eval()

# --- 6. Load & Prepare Test Dataset -----------------------
print(f"📂 Loading test file: {TEST_FILE}")
df_test = pd.read_csv(TEST_FILE)
df_test.columns = df_test.columns.str.strip()

if "Label" not in df_test.columns:
    raise ValueError("Test dataset must contain a 'Label' column.")

# Clean numeric data
df_test = df_test.replace([np.inf, -np.inf], np.nan).dropna()
labels = df_test["Label"].apply(lambda x: 0 if "BENIGN" in x else 1).values
X_test = clean_cicids(df_test)
X_test = scaler.transform(X_test)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
print(f"✅ Test data prepared: {X_test_tensor.shape[0]} samples")

# --- 7. Inference & Error Calculation ---------------------
with torch.no_grad():
    recon = model(X_test_tensor)
    errors = ((X_test_tensor - recon) ** 2).mean(dim=1).numpy()

# threshold = np.percentile(errors, 95)
# preds = (errors > threshold).astype(int)

# print("=== Threshold Tuning Summary ===")
# for p in [90, 92, 94, 95, 97]:
#     threshold = np.percentile(errors, p)
#     preds = (errors > threshold).astype(int)
#     recall = recall_score(labels, preds)
#     precision = precision_score(labels, preds)
#     print(f"{p}th percentile -> Threshold={threshold:.6f} | Recall={recall:.3f} | Precision={precision:.3f}")

# # keep last threshold for context (the last percentile in the loop)
# print(f"\nFinal threshold (from {p}th percentile): {threshold:.6f}")
# print(f"Detected anomalies: {preds.sum()} / {len(preds)}")

# --- Threshold Tuning and Manual Selection ---
percentiles = [85, 88, 90, 92, 94, 95, 97, 98, 99]
results = []

print("=== Threshold Tuning Summary ===")
for p in percentiles:
    threshold = np.percentile(errors, p)
    preds = (errors > threshold).astype(int)
    recall = recall_score(labels, preds)
    precision = precision_score(labels, preds)
    f1 = f1_score(labels, preds)
    results.append((p, threshold, recall, precision, f1))
    print(f"{p}th percentile -> Threshold={threshold:.6f} | Recall={recall:.3f} | Precision={precision:.3f} | F1={f1:.3f}")

# --- Choose a percentile dynamically ---
print("\nYou can select a percentile from the list above (e.g., 90, 92, 95):")
selected_p = float(input("Enter desired percentile: ") or 95)  # default to 95 if blank

# Find matching result
selected = next((r for r in results if r[0] == selected_p), None)
if selected is None:
    print(f"⚠️ Invalid percentile! Defaulting to 95th.")
    selected = next((r for r in results if r[0] == 95), results[-1])

p, threshold, recall, precision, f1 = selected
preds = (errors > threshold).astype(int)

print(f"\n✅ Selected Percentile: {p}th")
print(f"→ Threshold: {threshold:.6f}")
print(f"→ Recall: {recall:.3f}, Precision: {precision:.3f}, F1: {f1:.3f}")
print(f"→ Detected anomalies: {preds.sum()} / {len(preds)}")

# --- 8. Metrics & Confusion Matrix ------------------------
print("\n=== Classification Report ===")
print(classification_report(labels, preds, target_names=["Benign", "Attack"], digits=4))

cm = confusion_matrix(labels, preds)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Pred:Benign', 'Pred:Attack'],
            yticklabels=['True:Benign', 'True:Attack'])
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# --- 9. ROC-AUC & ROC Curve -------------------------------
auc = roc_auc_score(labels, errors)
fpr, tpr, _ = roc_curve(labels, errors)
print("ROC-AUC:", round(auc, 4))

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()

# --- 10. Error Distribution Plot --------------------------
plt.figure(figsize=(7,4))
plt.hist(errors[labels == 0], bins=60, alpha=0.6, label="Benign")
plt.hist(errors[labels == 1], bins=60, alpha=0.6, label="Attack")
plt.axvline(threshold, color='r', linestyle='--', label='Threshold')
plt.xlabel("Reconstruction Error")
plt.ylabel("Count")
plt.title("Error Distribution: Benign vs Attack")
plt.legend()
plt.tight_layout()
plt.show()

print("\n✅ Evaluation complete!")
