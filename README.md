# CYSE 499 Assignment 2: Sentiment Classification of Movie Reviews

Binary sentiment classifier for the Pang and Lee movie review polarity corpus (`0` = negative, `1` = positive).

## Repository layout

| Path | Contents |
| --- | --- |
| `stage1_notebook.ipynb` | Model development, training and public test evaluation |
| `model_checkpoint/` | Everything needed to reload the trained model |
| `public_test_predictions.csv` | Predictions on the public test set (`id,predicted_label`) |
| `requirements.txt` | Python dependencies |
| `data/` | `train.csv` and `public_test.csv` |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

TODO: how to run the notebook, and how to generate predictions from the saved checkpoint without retraining.
