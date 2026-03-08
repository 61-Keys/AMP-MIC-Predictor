"""
AMP-MIC-Predictor: Predict antimicrobial peptide MIC against target pathogens.

Usage:
    python predict.py --sequence KLFKFLKFK --pathogen "Escherichia coli"
    python predict.py --fasta peptides.fasta --pathogen "Staphylococcus aureus"
"""

import argparse
import sys
import torch
import torch.nn as nn
import numpy as np

SUPPORTED_PATHOGENS = [
    "Acinetobacter baumannii", "Bacillus megaterium", "Bacillus subtilis",
    "Enterococcus faecalis", "Enterococcus faecium", "Escherichia coli",
    "Klebsiella pneumoniae", "Listeria monocytogenes", "Micrococcus luteus",
    "Pseudomonas aeruginosa", "Pseudomonas syringae", "Salmonella enterica",
    "Staphylococcus aureus", "Staphylococcus epidermidis",
    "Streptococcus mutans", "Streptococcus pyogenes"
]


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


def get_esm_embedding(sequence, tokenizer, esm_model, device):
    inputs = tokenizer([sequence], return_tensors="pt", padding=True, truncation=True, max_length=102)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = esm_model(**inputs)
    attention_mask = inputs['attention_mask'].unsqueeze(-1)
    hidden_states = outputs.last_hidden_state
    masked_hidden = hidden_states * attention_mask
    mean_pooled = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1)
    return mean_pooled


def predict(sequence, pathogen, model, tokenizer, esm_model, pathogen_to_idx, device):
    standard_aa = set('ACDEFGHIKLMNPQRSTVWY')
    if not all(c in standard_aa for c in sequence):
        bad = [c for c in sequence if c not in standard_aa]
        print(f"Warning: Non-standard amino acids found: {set(bad)}")

    if pathogen not in pathogen_to_idx:
        print(f"Error: Unknown pathogen '{pathogen}'")
        print(f"Supported: {', '.join(sorted(pathogen_to_idx.keys()))}")
        sys.exit(1)

    emb = get_esm_embedding(sequence, tokenizer, esm_model, device)
    p_idx = torch.LongTensor([pathogen_to_idx[pathogen]]).to(device)

    model.eval()
    with torch.no_grad():
        logmic = model(emb, p_idx).item()

    mic_um = 10 ** logmic
    return logmic, mic_um


def main():
    parser = argparse.ArgumentParser(description="Predict AMP MIC against target pathogen")
    parser.add_argument("--sequence", type=str, help="Peptide amino acid sequence")
    parser.add_argument("--fasta", type=str, help="Path to FASTA file with peptide sequences")
    parser.add_argument("--pathogen", type=str, required=True, help="Target pathogen name")
    parser.add_argument("--model", type=str, default="models/amp_mic_predictor_v1.pt", help="Model path")
    parser.add_argument("--list-pathogens", action="store_true", help="List supported pathogens")
    args = parser.parse_args()

    if args.list_pathogens:
        print("Supported pathogens:")
        for p in SUPPORTED_PATHOGENS:
            print(f"  {p}")
        return

    if not args.sequence and not args.fasta:
        parser.error("Provide --sequence or --fasta")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    print("Loading model...")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    pathogen_to_idx = checkpoint['pathogen_to_idx']
    config = checkpoint['model_config']

    model = PathogenConditionedMLP(**config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Load ESM-2
    print("Loading ESM-2 (this may take a moment)...")
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    esm_model = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D").to(device).eval()

    # Predict
    sequences = []
    if args.sequence:
        sequences = [(args.sequence, "input")]
    elif args.fasta:
        name = ""
        seq = ""
        with open(args.fasta) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if seq:
                        sequences.append((seq, name))
                    name = line[1:]
                    seq = ""
                else:
                    seq += line
            if seq:
                sequences.append((seq, name))

    print(f"\nPredictions against {args.pathogen}:")
    print(f"{'Sequence':<40s} {'logMIC':>8s} {'MIC (µM)':>10s} {'Potency':>10s}")
    print("-" * 72)

    for seq, name in sequences:
        logmic, mic_um = predict(seq, args.pathogen, model, tokenizer, esm_model, pathogen_to_idx, device)
        if mic_um < 10:
            potency = "Excellent"
        elif mic_um < 50:
            potency = "Good"
        elif mic_um < 300:
            potency = "Moderate"
        else:
            potency = "Weak/Inactive"

        display_seq = seq[:35] + "..." if len(seq) > 35 else seq
        print(f"{display_seq:<40s} {logmic:>8.2f} {mic_um:>10.1f} {potency:>10s}")


if __name__ == "__main__":
    main()
