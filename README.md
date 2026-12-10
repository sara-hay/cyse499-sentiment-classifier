# CYSE 499 Assignment 2: Sentiment Classification of Movie Reviews
 
Binary sentiment classifier for the Pang and Lee movie review polarity corpus (`0` = negative, `1` = positive).
 
Frozen `distilbert-base-uncased` encoder used as a fixed feature extractor ([CLS] vector, head-and-tail truncation, MAX_LEN = 256) w/ a small MLP head (768 -> 128 -> 2). Five heads are trained w/ 5-fold stratified CV on `train.csv`, and predictions average all five heads at a threshold tuned on out-of-fold training predictions (0.56).
 
## Repository layout
 
| Path | Contents |
| --- | --- |
| `stage1_notebook.ipynb` | Model development, training and public test evaluation |
| `model_checkpoint/` | Everything needed to reload the trained model |
| `public_test_predictions.csv` | Predictions on the public test set (`id,predicted_label`) |
| `requirements.txt` | Python dependencies |
| `data/` | `train.csv` and `public_test.csv` |
 
`model_checkpoint/` contains:
 
| File | Contents |
| --- | --- |
| `fold_heads.pt` | State dicts for the 5 trained classification heads (~1.9 MB) |
| `config.json` | `model_name`, `max_len`, and tuned `threshold` |
| `tokenizer.json`, `tokenizer_config.json` | Saved DistilBERT tokenizer |
 
The frozen encoder weights are not stored; they are downloaded from Hugging Face (`distilbert-base-uncased`) on first run, so internet access is needed once.
 
## Setup
 
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
 
## Running
 
Put `train.csv` and `public_test.csv` in `data/`, then open the notebook and run all cells top to bottom (Kernel > Restart & Run All):
 
```bash
jupyter notebook stage1_notebook.ipynb
```
 
A full run extracts [CLS] features, trains the 5 fold heads, tunes the threshold on out-of-fold predictions, saves `model_checkpoint/`, and writes `public_test_predictions.csv`. Everything runs on CPU.
 
### Predicting from the saved checkpoint (no retraining)
 
Run only these cells, in order:
 
1. 0. Setup
2. 1. Load the data
3. S1: Model Architecture (imports and `encode_head_tail`)
4. Reload the checkpoint
5. S4: Public Test Evaluation
 
Skip the S3 training cell and the Save cell, since they retrain and overwrite `model_checkpoint/`.
 
To predict on another file (e.g. `hidden_test.csv`), load it in place of `pub_df` before running the S4 cell. The file needs `id` and `text` columns, plus `label` for the accuracy and confusion matrix.
 