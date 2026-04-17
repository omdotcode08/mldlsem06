# Experiment 09 — RNN / LSTM for Sentiment Analysis

## Objective
Implement LSTM and GRU networks for **binary text sentiment classification** (positive/negative movie reviews).

## Dataset
**IMDB Movie Reviews** — 50 000 reviews (25K train / 25K test); built-in Keras dataset.  
Vocabulary: top 10 000 most frequent words. Max sequence length: 300 tokens.

## Architectures

### LSTM
```
Embedding(10000, 128) → SpatialDropout(0.2)
  → LSTM(128, return_sequences=True) → LSTM(64)
  → Dense(64, ReLU) → Dropout(0.5)
  → Dense(1, Sigmoid)
```

### GRU (comparison)
```
Embedding(10000, 128) → SpatialDropout(0.2)
  → GRU(128, return_sequences=True) → GRU(64)
  → Dense(64, ReLU) → Dropout(0.5)
  → Dense(1, Sigmoid)
```
- **Loss**: Binary Cross-Entropy
- **Callbacks**: EarlyStopping (patience=4), ReduceLROnPlateau (patience=2)

## Key Steps
1. Load, pad, and truncate sequences to length 300
2. Train LSTM model, evaluate on test set
3. Train GRU model (same architecture, GRU cells)
4. Compare accuracy; generate confusion matrix & confidence distribution

## Generated Plots
| File | Description |
|------|-------------|
| `rnn_training_history.png` | LSTM & GRU accuracy + loss curves (2×2 grid) |
| `rnn_confusion_matrix.png` | LSTM confusion matrix (Neg/Pos) |
| `rnn_model_comparison.png` | LSTM vs GRU accuracy bar chart |
| `rnn_confidence_distribution.png` | Predicted probability distribution (true pos/neg) |

## Expected Accuracy
~86–89% on IMDB test set.

## Run
```bash
python experiment09.py
```
