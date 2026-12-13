# Iris flower classification with PyTorch

**Amdor mini project · Circle 1 · Kez, Ade and Joshua**

[Original notebook](Iris.ipynb) · [Project report](reports/iris-report.pdf) · [Results](results/original.csv) · [Portfolio](https://kezarmani.github.io/)

We trained a multilayer perceptron to identify setosa, versicolor and virginica from four flower measurements. Of 30 held-out flowers, the saved notebook run classified 28 correctly. The comparison table records 29 correct predictions for each of the two higher learning rates.

## Recorded comparison

| Learning rate | Accuracy | Weighted precision | Weighted recall | Weighted F1 |
|---|---:|---:|---:|---:|
| 0.001 | 93.33% | 0.9333 | 0.9333 | 0.9333 |
| 0.005 | 96.67% | 0.9697 | 0.9667 | 0.9666 |
| 0.008 | 96.67% | 0.9697 | 0.9667 | 0.9666 |

![Correct and missed classifications by learning rate](results/comparison.png)

The original notebook trains at 0.001 and includes the other experiments as manually entered values. The comparison table and plotting code give the correct rates of 0.005 and 0.008. One paragraph in the original mistakenly lists 0.05 and 0.08. The saved 0.001 run ends at validation loss 0.3388, while the separate comparison records 0.3916. Both are preserved. The comparison is historical and does not update when training cells run.

## Method

- Stratified split of 90 training, 30 validation and 30 test examples. Fit the standard scaler on training data only.
- NumPy and split seed 42, PyTorch seed 53, batch size 16.
- Five hidden layers of 50 ReLU units, three output logits, Adam and cross-entropy loss for ten epochs.

A single additional correct prediction changes accuracy by 3.33 percentage points. Repeated validation across seeds would help assess whether the difference persists.

## Run locally

From the repository root in a Python virtual environment, run

```bash
python -m pip install -r requirements.txt
python -m jupyterlab Iris.ipynb
```

Run the notebook from top to bottom to train the baseline. For a fresh comparison, run `python train.py`. This separate script is a reconstruction that uses the documented settings and writes new metrics, loss curves and confusion matrices to `runs/`. Results may vary with implementation details and software versions.
