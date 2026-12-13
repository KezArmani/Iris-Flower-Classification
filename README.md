# Iris flower classification with PyTorch

[Okezie Njoku](https://kezarmani.github.io/) · [Notebook](Iris.ipynb) · [Project report](reports/iris-report.pdf) · [Illustration](reports/iris.png)

How much difference did the learning rate make when training a five-layer multilayer perceptron? In my original experiment, the two higher rates each classified one more flower correctly on the same 30 test samples.

| Adam learning rate | Correct | Accuracy | F1 |
|---|---:|---:|---:|
| 0.001 | 28/30 | 93.33% | 0.9333 |
| 0.005 | 29/30 | 96.67% | 0.9666 |
| 0.008 | 29/30 | 96.67% | 0.9666 |

![Original test results](results/comparison.png)

## Method

I used sepal and petal length and width to distinguish setosa, versicolor and virginica. The network takes four measurements, passes them through five hidden layers of 50 ReLU units each and returns three logits. Training used cross-entropy loss and Adam for ten epochs. The scaler learns from training examples only.

## Run a fresh experiment

Open Iris.ipynb in Colab or install the dependencies in a virtual environment and run either command below after installation.

```bash
python -m pip install -r requirements.txt
python train.py
```

For an interactive session use `python -m jupyterlab Iris.ipynb`. The notebook and script contain the same experiment. New metrics, loss curves and confusion matrices go into `runs/`.

This is a reconstruction from the documented settings. It uses a stratified 90/30/30 split, seed 42, batches of 16 and macro averages. The original batch size and exact sample order were unavailable. Results may differ from the [original metrics](results/original.csv).

A single error moves accuracy by 3.33 percentage points here. To choose a rate, compare validation losses across several seeds before evaluating on fresh test data.
