# Data Poison Detection for Distributed Machine Learning

A small distributed ML setup that shows how poisoned training data hurts a
model and how filtering it out restores accuracy. A center server splits a
dataset between two worker nodes over TCP sockets; each worker trains an SVM
with and without poison detection and reports both accuracies back.

The dataset is the UCI heart disease data (`heart.csv`, 13 features plus a
binary `target`).

## Architecture

```
            CenterServer (Tkinter GUI)
            /                        \
   TCP localhost:2222        TCP localhost:3333
          |                          |
       Worker1                    Worker2
```

- **CenterServer** (`CenterServer/DistributedCenterServer.py`): loads the CSV,
  splits it in half, sends a share to each worker as JSON, averages the
  accuracies they return, runs the Semi-DML scheme locally and plots a
  comparison bar chart.
- **Worker1 / Worker2** (`Worker1/Worker1.py`, `Worker2/Worker2.py`): socket
  servers that receive a dataset share and train two models:
  - *Existing SVM*: plain `svm.SVC` trained on the poisoned data.
  - *Basic DML*: `IsolationForest(contamination=0.1)` removes the most
    anomalous 10% of training rows, then trains `svm.SVC`.
- **Semi-DML**: the center server runs the same IsolationForest + SVM pipeline
  on the full dataset.

## Poisoning

Before training, each model's training set gets 10% extra rows: copies of
real rows with every feature multiplied by a random factor between 3 and 6 and
the label flipped. The test set is left clean, so both models are scored on
the same real data.

## Results

Average of 100 runs on `heart.csv`:

| Data | Existing SVM | With poison detection |
|------|--------------|-----------------------|
| Full dataset (303 rows) | 56.7% +- 6.7 | 64.6% +- 6.2 |
| One worker's half (151 rows) | 59.4% +- 8.1 | 59.3% +- 7.1 |

One run through the GUI (Upload, Divide, Basic-DML, Semi-DML, Graph):

![Accuracy comparison](images/accuracy_graph.png)

Single runs vary a lot. Detection helps on the full dataset. On a worker's half the test set is only
31 rows, so single runs swing by several points and the two models come out
even on average.

## Run

Install dependencies (Python 3, Tkinter included with standard Python):

```bash
pip install -r requirements.txt
```

Start each part in its own terminal, workers first:

```bash
cd Worker1 && python Worker1.py
cd Worker2 && python Worker2.py
cd CenterServer && python DistributedCenterServer.py
```

On Windows you can double-click `run.bat` in each folder instead.

In the GUI: **Upload Dataset** (pick `dataset/heart.csv`), **Divide Dataset**,
**Distribute Dataset & Run Basic-DML**, **Run Semi-DML**, then
**Accuracy Comparison Graph**.

## Files

| Path | Purpose |
|------|---------|
| `CenterServer/` | GUI and coordinator, sample dataset |
| `Worker1/`, `Worker2/` | Worker nodes; `dataset.csv` is overwritten with the share received |
| `Data Poison Detection Schemes for Distributed Machine Learning.docx` | Project report |
| `business.zip` | Extra CSV (NZ business financial data), not used by the code |
