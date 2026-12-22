# SentiUrdu AI

Emotion classification for Urdu tweets. Each tweet is assigned one of six emotions: joy, sad, disgust, angry, fear or surprise.

| File | Contents |
|---|---|
| `Machine Learning.ipynb` | TF-IDF and count features with Logistic Regression, Linear SVM, Naive Bayes, Decision Tree and Random Forest |
| `Deep learning.ipynb` | LSTM, BiLSTM and GRU networks with Word2Vec and FastText embeddings |
| `Urdu Tweets Dataset.xlsx` | The dataset (about 95 MB) |
| `requirements.txt` | Python packages, with the versions used for the results below |

## Setup

Tested with Python 3.13 on Windows 11.

```bash
git clone https://github.com/umarfarooqopf-collab/SentiUrdu-AI.git
cd SentiUrdu-AI
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Open either notebook in Jupyter or VS Code, select the `.venv` kernel and choose **Run All**. To run them from the command line instead:

```bash
jupyter execute --inplace "Machine Learning.ipynb"
jupyter execute --inplace "Deep learning.ipynb"
```

Keep the dataset in the same folder as the notebooks. The first run downloads the NLTK tokenizer data. On a 20-thread CPU, with both notebooks running at once, the machine learning notebook took about 6 minutes and the deep learning notebook about 16. TensorFlow does not support GPUs on native Windows; use WSL2 for GPU training.

## Method

1. **Data:** the `File 1` sheet has 1,048,000 tweets, of which 533,429 are labelled. The smaller `File 2` sheet is not used.
2. **Labels:** spelling and formatting are cleaned up (`['Joy']`, `Joy , Joy`, `Surprice`). Tweets with more than one emotion are dropped, leaving 521,007.
3. **Text:** URLs, digits, punctuation, emojis and stop words are removed. Letter variants and diacritics are normalized with `urduhack`.
4. **Duplicates:** 99,856 repeated tweets are removed, leaving 409,118. This keeps copies of a tweet from appearing in both training and test data.
5. **Split:** 72% training, 8% validation and 20% test, with the same class proportions in each. Vectorizers, tokenizer, embeddings and class weights are fitted on training data only.
6. **Model choice:** the best model is picked by validation Macro F1. The test set is only used to report results.

## Results

Scores are on the test set of 81,824 tweets. About 87% of the tweets are joy, so always answering "joy" already gives 0.868 accuracy. **Macro F1**, which counts all six emotions equally, is the more useful score.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Always "joy" (baseline) | 0.8681 | 0.1549 | 0.8068 |
| **Linear SVM, TF-IDF unigrams + bigrams (best ML)** | 0.8405 | **0.2690** | 0.8366 |
| Multinomial Naive Bayes, count unigrams + bigrams | 0.8587 | 0.2502 | 0.8399 |
| **BiLSTM, FastText (best DL)** | 0.8641 | **0.2473** | 0.8429 |
| LSTM, FastText | 0.8699 | 0.2441 | 0.8451 |
| GRU, FastText | 0.8702 | 0.2411 | 0.8447 |

F1 score per emotion for the two best models:

| Emotion | Test tweets | Linear SVM | BiLSTM |
|---|---|---|---|
| joy | 71,029 | 0.92 | 0.93 |
| sad | 7,256 | 0.42 | 0.42 |
| angry | 479 | 0.12 | 0.14 |
| disgust | 2,561 | 0.08 | 0.00 |
| fear | 276 | 0.04 | 0.00 |
| surprise | 223 | 0.04 | 0.00 |

The notebooks contain the results for every model. Both notebooks give the same results on every run. The deep learning models all score close together (Macro F1 0.235–0.247), so treat them as roughly equal rather than reading much into which one comes first.

## Limitations

- The models recognise joy well and sadness moderately. They are not reliable for anger, disgust, fear or surprise.
- The labels appear to come from the emojis in each tweet, not from human annotators, so some are wrong. Emojis are removed before training so that the models cannot simply read the label from them.
- Only exact duplicates (after cleaning) are removed. Near-identical tweets may still appear in both training and test data.
