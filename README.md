# AMP-MIC-Predictor

**Pathogen-specific antimicrobial peptide activity prediction using ESM-2 embeddings.**

Predicts the Minimum Inhibitory Concentration (MIC) of antimicrobial peptides against 16 bacterial species using a single unified model. Given a peptide sequence and a target pathogen, the model outputs a predicted MIC value.

## Why This Matters

Antimicrobial resistance kills 1.27 million people per year. Antimicrobial peptides (AMPs) are promising alternatives to traditional antibiotics, but predicting which peptide works against which bacterium remains a bottleneck. Existing tools either do binary classification (AMP yes/no) or predict MIC for only 1-2 species with separate models.

**This model predicts MIC across 16 pathogens in a single architecture**, enabling cross-species knowledge transfer — learning from abundant *E. coli* data helps predict activity against rarer pathogens like *A. baumannii*.

## Results

### Model Comparison (Test Set)

| Model | MSE (logMIC) | Pearson r | Spearman ρ |
|-------|:---:|:---:|:---:|
| Random Forest + Physicochemical | 0.691 | 0.764 | 0.725 |
| ESM-2 + MLP (no pathogen info) | 0.596 | 0.800 | 0.746 |
| **ESM-2 + Pathogen-Conditioned MLP (ours)** | **0.522** | **0.828** | **0.772** |

Adding pathogen conditioning improves Pearson r from 0.800 → 0.828, confirming that pathogen identity carries meaningful signal for MIC prediction.

### Per-Pathogen Performance

| Pathogen | Gram | N (test) | Pearson r | Spearman ρ |
|----------|:----:|:---:|:---:|:---:|
| *Escherichia coli* | − | 3,829 | **0.869** | 0.772 |
| *Staphylococcus aureus* | + | 3,669 | **0.866** | 0.771 |
| *Bacillus megaterium* | + | 29 | 0.757 | 0.689 |
| *Bacillus subtilis* | + | 172 | 0.571 | 0.566 |
| *Streptococcus mutans* | + | 19 | 0.572 | 0.528 |
| *Staphylococcus epidermidis* | + | 134 | 0.437 | 0.429 |
| *Streptococcus pyogenes* | + | 27 | 0.510 | 0.558 |
| *Micrococcus luteus* | + | 90 | 0.511 | 0.526 |
| *Enterococcus faecalis* | + | 34 | 0.470 | 0.466 |
| *Enterococcus faecium* | + | 12 | 0.432 | 0.504 |
| *Salmonella enterica* | − | 132 | 0.387 | 0.389 |
| *Klebsiella pneumoniae* | − | 59 | 0.301 | 0.259 |
| *Pseudomonas aeruginosa* | − | 237 | 0.299 | 0.274 |
| *Acinetobacter baumannii* | − | 36 | 0.261 | 0.237 |
| *Pseudomonas syringae* | − | 30 | 0.187 | 0.266 |
| *Listeria monocytogenes* | + | 32 | 0.113 | 0.104 |

Performance correlates with data availability. The model excels on *E. coli* and *S. aureus* (r > 0.86) and provides moderate predictions for species with 100+ training samples.

## Quick Start

### Predict MIC for a peptide

```bash
python predict.py --sequence KLFKFLKFK --pathogen "Escherichia coli"
```

### Supported pathogens

```
Acinetobacter baumannii    Klebsiella pneumoniae
Bacillus megaterium         Listeria monocytogenes
Bacillus subtilis           Micrococcus luteus
Enterococcus faecalis       Pseudomonas aeruginosa
Enterococcus faecium        Pseudomonas syringae
Escherichia coli            Salmonella enterica
Staphylococcus aureus       Staphylococcus epidermidis
Streptococcus mutans        Streptococcus pyogenes
```

## Architecture

```
Peptide sequence → ESM-2 (650M, frozen) → 1280-dim embedding
                                                              → concat → MLP → logMIC
Pathogen name    → Learned embedding (32-dim)
```

- **Input**: Peptide amino acid sequence + target pathogen name
- **Output**: Predicted log₁₀(MIC in µM). Lower = more potent.
- **Model size**: ~1.1M trainable parameters (ESM-2 is frozen)
- **Training data**: 43,248 peptide-pathogen pairs from DBAASP via AMPGen

## Dataset

- **Source**: [AMPGen](https://github.com/xiyanxiongnico/AMPGen) (compiled from DBAASP, APD, DRAMP, and other databases)
- **Size**: 43,248 peptide-pathogen pairs, 20,853 unique sequences, 16 pathogens
- **Split**: Grouped by sequence (no sequence leakage between train/val/test)
- **Target**: logMIC = log₁₀(MIC in µM)

## Installation

```bash
git clone https://github.com/61-Keys/AMP-MIC-Predictor.git
cd AMP-MIC-Predictor
pip install torch transformers fair-esm numpy pandas
```

## Project Structure

```
AMP-MIC-Predictor/
├── README.md
├── predict.py              # CLI inference script
├── data/
│   └── amp_dataset_v1.csv  # Processed training data
├── models/
│   └── amp_mic_predictor_v1.pt  # Trained model weights
├── results/
│   ├── results_comparison.csv
│   └── results_per_pathogen.csv
└── scripts/
    └── train.py            # Training notebook (Colab)
```

## Limitations

- Performance is data-dependent: pathogens with <100 training examples show weak predictions
- MIC values are in µM (micromolar), not µg/mL — conversion requires molecular weight
- Model uses frozen ESM-2 embeddings; fine-tuning ESM-2 may improve results
- No external validation set yet (planned for v2)
- Sequence-based splitting used; MMseqs2 clustering-based splits planned for v2

## Citation

If you use this work, please cite:

```
@software{amp_mic_predictor,
  author = {Asutosh Rath},
  title = {AMP-MIC-Predictor: Pathogen-Specific Antimicrobial Peptide Activity Prediction},
  year = {2026},
  url = {https://github.com/61-Keys/AMP-MIC-Predictor}
}
```

## License

MIT
