"""
AMP MIC Prediction - Phase 2: ESM-2 Embeddings + Baselines
===========================================================
Run this on Google Colab Pro with GPU runtime.

Steps:
1. Extract ESM-2 embeddings for all peptides
2. Train physicochemical baseline (Random Forest)
3. Train ESM-2 + MLP baseline (no pathogen conditioning)
4. Train ESM-2 + pathogen-conditioned MLP (our model)
5. Evaluate all models per-pathogen

Upload amp_dataset_v1.csv to Colab before running.
"""

# ============================================================
# Cell 1: Setup & Installs
# ============================================================

import os
os.environ["HF_TOKEN"] = "YOUR_HF_TOKEN_HERE"  # <-- SET THIS FIRST!

!pip install -q torch transformers accelerate fair-esm pandas scikit-learn matplotlib seaborn

import torch
import pandas as pd
import numpy as np
from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

# ============================================================
# Cell 2: Load Dataset
# ============================================================

df = pd.read_csv("amp_dataset_v1.csv")
print(f"Dataset: {len(df)} rows, {df['sequence'].nunique()} unique sequences, {df['pathogen'].nunique()} pathogens")
print(f"\nPathogen distribution:")
print(df['pathogen'].value_counts())
print(f"\nlogMIC stats:")
print(df['logMIC'].describe())

# ============================================================
# Cell 3: Extract ESM-2 Embeddings
# ============================================================

"""
This is the most compute-heavy step.
We extract ONE embedding per unique sequence, then reuse across pathogens.
ESM-2-650M: 1280-dim embedding per sequence.
~20K unique sequences × ~30 avg length → should take 30-60 min on Colab GPU.
"""

from transformers import AutoTokenizer, AutoModel

model_name = "facebook/esm2_t33_650M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(model_name)
esm_model = AutoModel.from_pretrained(model_name).to(device).eval()

# Get unique sequences
unique_seqs = df['sequence'].unique()
print(f"Extracting embeddings for {len(unique_seqs)} unique sequences...")

# Extract in batches
BATCH_SIZE = 32
embeddings_dict = {}

for i in range(0, len(unique_seqs), BATCH_SIZE):
    batch_seqs = unique_seqs[i:i+BATCH_SIZE].tolist()
    
    inputs = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=102)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = esm_model(**inputs)
    
    # Mean pooling over sequence length (excluding padding)
    attention_mask = inputs['attention_mask'].unsqueeze(-1)
    hidden_states = outputs.last_hidden_state
    masked_hidden = hidden_states * attention_mask
    mean_pooled = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1)
    
    for j, seq in enumerate(batch_seqs):
        embeddings_dict[seq] = mean_pooled[j].cpu().numpy()
    
    if (i // BATCH_SIZE) % 50 == 0:
        print(f"  Processed {i + len(batch_seqs)}/{len(unique_seqs)} sequences")

print(f"Done! Extracted {len(embeddings_dict)} embeddings of dim {list(embeddings_dict.values())[0].shape}")

# Save embeddings
np.savez_compressed("esm2_embeddings.npz", **{seq: emb for seq, emb in embeddings_dict.items()})
print("Saved to esm2_embeddings.npz")

# ============================================================
# Cell 4: Build Feature Matrices
# ============================================================

# Map embeddings to full dataset
X_esm = np.array([embeddings_dict[seq] for seq in df['sequence']])
y = df['logMIC'].values
y_binary = df['active'].values

print(f"X_esm shape: {X_esm.shape}")
print(f"y shape: {y.shape}")

# Pathogen encoding (one-hot)
pathogen_to_idx = {p: i for i, p in enumerate(sorted(df['pathogen'].unique()))}
n_pathogens = len(pathogen_to_idx)
pathogen_onehot = np.zeros((len(df), n_pathogens))
for i, p in enumerate(df['pathogen']):
    pathogen_onehot[i, pathogen_to_idx[p]] = 1

print(f"Pathogen one-hot shape: {pathogen_onehot.shape}")
print(f"Pathogen mapping: {pathogen_to_idx}")

# Physicochemical features (simple baseline)
def compute_physico_features(seq):
    """Compute basic physicochemical features for a peptide sequence."""
    aa_charge = {'K': 1, 'R': 1, 'H': 0.5, 'D': -1, 'E': -1}
    aa_hydro = {
        'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
        'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
        'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
        'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
    }
    
    length = len(seq)
    charge = sum(aa_charge.get(aa, 0) for aa in seq)
    hydro = np.mean([aa_hydro.get(aa, 0) for aa in seq]) if length > 0 else 0
    
    # Fraction of each amino acid type
    polar = sum(1 for aa in seq if aa in 'STNQCY') / max(length, 1)
    positive = sum(1 for aa in seq if aa in 'KRH') / max(length, 1)
    negative = sum(1 for aa in seq if aa in 'DE') / max(length, 1)
    hydrophobic = sum(1 for aa in seq if aa in 'AILMFWV') / max(length, 1)
    
    return [length, charge, hydro, polar, positive, negative, hydrophobic]

X_physico = np.array([compute_physico_features(seq) for seq in df['sequence']])
print(f"Physicochemical features shape: {X_physico.shape}")

# ============================================================
# Cell 5: Train/Val/Test Split (by sequence similarity)
# ============================================================

"""
IMPORTANT: We split by SEQUENCE to prevent data leakage.
The same peptide tested against multiple pathogens must be in the same split.
For V1 we use random sequence-level split. 
TODO: Use MMseqs2 clustering at 40% identity for proper splits.
"""

from sklearn.model_selection import GroupShuffleSplit

# Group by sequence - all entries for same sequence go to same split
groups = df['sequence'].values

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_val_idx, test_idx = next(gss.split(X_esm, y, groups))

gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=42)  # 0.125 of 0.8 = 0.1
train_idx, val_idx = next(gss2.split(X_esm[train_val_idx], y[train_val_idx], groups[train_val_idx]))
train_idx = train_val_idx[train_idx]
val_idx = train_val_idx[val_idx]

print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
print(f"Train sequences: {len(set(groups[train_idx]))}")
print(f"Val sequences: {len(set(groups[val_idx]))}")
print(f"Test sequences: {len(set(groups[test_idx]))}")

# Verify no sequence leaks
train_seqs = set(groups[train_idx])
val_seqs = set(groups[val_idx])
test_seqs = set(groups[test_idx])
assert len(train_seqs & val_seqs) == 0, "LEAK: train/val overlap!"
assert len(train_seqs & test_seqs) == 0, "LEAK: train/test overlap!"
assert len(val_seqs & test_seqs) == 0, "LEAK: val/test overlap!"
print("No sequence leakage between splits!")

# ============================================================
# Cell 6: Baseline 1 - Random Forest on Physicochemical Features
# ============================================================

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from scipy.stats import spearmanr, pearsonr

print("=" * 60)
print("BASELINE 1: Random Forest on Physicochemical Features")
print("=" * 60)

# Add gram type to physico features
X_baseline1 = np.hstack([X_physico, df[['gram_negative']].values])

rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X_baseline1[train_idx], y[train_idx])

y_pred_rf = rf.predict(X_baseline1[test_idx])
mse_rf = mean_squared_error(y[test_idx], y_pred_rf)
pearson_rf = pearsonr(y[test_idx], y_pred_rf)[0]
spearman_rf = spearmanr(y[test_idx], y_pred_rf)[0]

print(f"MSE: {mse_rf:.4f}")
print(f"Pearson r: {pearson_rf:.4f}")
print(f"Spearman ρ: {spearman_rf:.4f}")

# ============================================================
# Cell 7: Baseline 2 - ESM-2 + MLP (NO pathogen conditioning)
# ============================================================

import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

print("\n" + "=" * 60)
print("BASELINE 2: ESM-2 + MLP (no pathogen conditioning)")
print("=" * 60)

class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        return self.net(x).squeeze(-1)

def train_mlp(model, X_train, y_train, X_val, y_val, epochs=100, lr=1e-3, batch_size=256):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()
    
    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.FloatTensor(X_val).to(device))
            val_loss = criterion(val_pred, torch.FloatTensor(y_val).to(device)).item()
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= 15:
            print(f"  Early stopping at epoch {epoch+1}")
            break
        
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}: train_loss={epoch_loss/len(train_dl):.4f}, val_loss={val_loss:.4f}")
    
    model.load_state_dict(best_state)
    return model

# Train Baseline 2
model_b2 = SimpleMLP(input_dim=1280).to(device)
model_b2 = train_mlp(model_b2, X_esm[train_idx], y[train_idx], X_esm[val_idx], y[val_idx])

model_b2.eval()
with torch.no_grad():
    y_pred_b2 = model_b2(torch.FloatTensor(X_esm[test_idx]).to(device)).cpu().numpy()

mse_b2 = mean_squared_error(y[test_idx], y_pred_b2)
pearson_b2 = pearsonr(y[test_idx], y_pred_b2)[0]
spearman_b2 = spearmanr(y[test_idx], y_pred_b2)[0]

print(f"\nMSE: {mse_b2:.4f}")
print(f"Pearson r: {pearson_b2:.4f}")
print(f"Spearman ρ: {spearman_b2:.4f}")

# ============================================================
# Cell 8: OUR MODEL - ESM-2 + Pathogen-Conditioned MLP
# ============================================================

print("\n" + "=" * 60)
print("OUR MODEL: ESM-2 + Pathogen-Conditioned MLP")
print("=" * 60)

class PathogenConditionedMLP(nn.Module):
    def __init__(self, esm_dim=1280, n_pathogens=16, pathogen_emb_dim=32, hidden_dim=512):
        super().__init__()
        self.pathogen_embedding = nn.Embedding(n_pathogens, pathogen_emb_dim)
        
        input_dim = esm_dim + pathogen_emb_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, esm_emb, pathogen_idx):
        path_emb = self.pathogen_embedding(pathogen_idx)
        x = torch.cat([esm_emb, path_emb], dim=-1)
        return self.net(x).squeeze(-1)

def train_conditioned_mlp(model, X_train, p_train, y_train, X_val, p_val, y_val, 
                          epochs=100, lr=1e-3, batch_size=256):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.MSELoss()
    
    train_ds = TensorDataset(
        torch.FloatTensor(X_train), torch.LongTensor(p_train), torch.FloatTensor(y_train)
    )
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for xb, pb, yb in train_dl:
            xb, pb, yb = xb.to(device), pb.to(device), yb.to(device)
            pred = model(xb, pb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        model.eval()
        with torch.no_grad():
            val_pred = model(
                torch.FloatTensor(X_val).to(device),
                torch.LongTensor(p_val).to(device)
            )
            val_loss = criterion(val_pred, torch.FloatTensor(y_val).to(device)).item()
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= 15:
            print(f"  Early stopping at epoch {epoch+1}")
            break
        
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}: train_loss={epoch_loss/len(train_dl):.4f}, val_loss={val_loss:.4f}")
    
    model.load_state_dict(best_state)
    return model

# Prepare pathogen indices
pathogen_indices = np.array([pathogen_to_idx[p] for p in df['pathogen']])

# Train our model
model_ours = PathogenConditionedMLP(n_pathogens=n_pathogens).to(device)
model_ours = train_conditioned_mlp(
    model_ours,
    X_esm[train_idx], pathogen_indices[train_idx], y[train_idx],
    X_esm[val_idx], pathogen_indices[val_idx], y[val_idx]
)

model_ours.eval()
with torch.no_grad():
    y_pred_ours = model_ours(
        torch.FloatTensor(X_esm[test_idx]).to(device),
        torch.LongTensor(pathogen_indices[test_idx]).to(device)
    ).cpu().numpy()

mse_ours = mean_squared_error(y[test_idx], y_pred_ours)
pearson_ours = pearsonr(y[test_idx], y_pred_ours)[0]
spearman_ours = spearmanr(y[test_idx], y_pred_ours)[0]

print(f"\nMSE: {mse_ours:.4f}")
print(f"Pearson r: {pearson_ours:.4f}")
print(f"Spearman ρ: {spearman_ours:.4f}")

# ============================================================
# Cell 9: Comparative Results Table
# ============================================================

print("\n" + "=" * 60)
print("RESULTS COMPARISON")
print("=" * 60)

results = pd.DataFrame({
    'Model': ['RF + Physicochemical', 'ESM-2 + MLP (no pathogen)', 'ESM-2 + Pathogen MLP (ours)'],
    'MSE': [mse_rf, mse_b2, mse_ours],
    'Pearson r': [pearson_rf, pearson_b2, pearson_ours],
    'Spearman ρ': [spearman_rf, spearman_b2, spearman_ours]
})
print(results.to_string(index=False))

# ============================================================
# Cell 10: Per-Pathogen Evaluation (Our Model)
# ============================================================

print("\n" + "=" * 60)
print("PER-PATHOGEN RESULTS (Our Model)")
print("=" * 60)

test_df = df.iloc[test_idx].copy()
test_df['y_true'] = y[test_idx]
test_df['y_pred'] = y_pred_ours

per_pathogen = []
for pathogen in sorted(df['pathogen'].unique()):
    subset = test_df[test_df['pathogen'] == pathogen]
    if len(subset) < 10:
        continue
    mse = mean_squared_error(subset['y_true'], subset['y_pred'])
    pr = pearsonr(subset['y_true'], subset['y_pred'])[0]
    sr = spearmanr(subset['y_true'], subset['y_pred'])[0]
    per_pathogen.append({
        'Pathogen': pathogen,
        'N': len(subset),
        'MSE': round(mse, 4),
        'Pearson': round(pr, 4),
        'Spearman': round(sr, 4)
    })

per_pathogen_df = pd.DataFrame(per_pathogen)
print(per_pathogen_df.to_string(index=False))

# ============================================================
# Cell 11: Save Everything
# ============================================================

# Save model
torch.save({
    'model_state_dict': model_ours.state_dict(),
    'pathogen_to_idx': pathogen_to_idx,
    'model_config': {
        'esm_dim': 1280,
        'n_pathogens': n_pathogens,
        'pathogen_emb_dim': 32,
        'hidden_dim': 512
    }
}, 'amp_mic_predictor_v1.pt')

# Save results
results.to_csv('results_comparison.csv', index=False)
per_pathogen_df.to_csv('results_per_pathogen.csv', index=False)

print("\nSaved: amp_mic_predictor_v1.pt, results_comparison.csv, results_per_pathogen.csv")
print("Done! 🎉")
