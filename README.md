# CNN for protein subcellular localisation

A 1D convolutional neural network (PyTorch) that predicts the subcellular compartment
of a protein from its amino-acid sequence alone.

Validation accuracy **0.87**, balanced accuracy **0.81** across 10 compartments.

## Data

Sequences from the [DeepLoc dataset](https://academic.oup.com/bioinformatics/article/33/21/3387/3931857)
(Almagro Armenteros *et al.*, *Bioinformatics* 2017).

| split | shape | |
|---|---|---|
| train | `(2423, 400, 20)` | `data/subcellular_localization/reduced_train.npz` |
| val   | `(635, 400, 20)`  | `data/subcellular_localization/reduced_val.npz` |

Classes: Nucleus, Cytoplasm, Extracellular, Mitochondrion, Cell membrane, ER,
Chloroplast, Golgi apparatus, Lysosome, Vacuole.

## Model

```
Conv1d(20→64, k=7)  → ReLU → MaxPool1d(2)
Conv1d(64→128, k=5) → ReLU → AdaptiveMaxPool1d(8) → Flatten
Linear(1024→128) → ReLU → Dropout(0.1) → Linear(128→10)
```

Adam (lr 1e-3), cross-entropy, batch size 64, early stopping on validation loss
(patience 25). `AdaptiveMaxPool1d` makes the classifier head independent of input
length, so variable-length sequences work without changing the architecture.

## Files

- `notebook.ipynb` — data loading, exploration, training run, evaluation plots
- `model.py` — `ProteinCNN`, training and evaluation loops
- `pytorchtools.py` — `EarlyStopping` helper, from the course materials
- `data/` — the dataset

---
Built as a project for the SIB course
[Diving into Deep Learning - Theory and Applications with PyTorch](https://www.sib.swiss/training/course/20261203_DEEPP)
(SIB Swiss Institute of Bioinformatics).