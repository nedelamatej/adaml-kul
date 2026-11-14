# [ADAML] Advanced Data Analysis and Machine Learning
#         Baseline Logistic Regression
#
# Lappeenranta-Lahti University of Technology
# School of Engineering Science
#
# Name: baseline_logistic_regression.py
# Aut.: Moriom Akter
#       Matej Nedela
#       Monowarul Sabbir
# Date: 14/11/2026
# Ver.: 1.0

import re

import contractions
import nltk
import numpy as np
from datasets import load_dataset
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

ds = load_dataset("stanfordnlp/imdb")

X_full = ds["train"]["text"]
y_full = ds["train"]["label"]

X_test = ds["test"]["text"]
y_test = ds["test"]["label"]

X_train, X_val, y_train, y_val = train_test_split(
    X_full, y_full, test_size=0.2, stratify=y_full, random_state=42
)

stop_words = set(stopwords.words("english")) - {"no", "nor", "not"}


def tokenize(review: str) -> list[str]:
    review = re.sub(r"<[^>]+>", " ", review)
    review = review.replace("-", " ")
    review = review.lower()
    review = contractions.fix(review)  # type: ignore[assignment]

    tokens = word_tokenize(review)

    return [token for token in tokens if token.isalpha() and token not in stop_words]


def vectorize(reviews: list[list[str]], vocabulary: dict[str, int]) -> csr_matrix:
    token_ids = []

    for review in reviews:
        token_ids.append([vocabulary[token] for token in review if token in vocabulary])

    rows, cols, data = [], [], []

    for row_idx, t_ids in enumerate(token_ids):
        unique_ids, counts = np.unique(t_ids, return_counts=True)

        for col_idx, count in zip(unique_ids, counts):
            rows.append(row_idx)
            cols.append(col_idx)
            data.append(count)

    return csr_matrix((data, (rows, cols)), shape=(len(reviews), len(vocabulary)))


X_train_tokens = [tokenize(review) for review in X_train]
X_val_tokens = [tokenize(review) for review in X_val]
X_test_tokens = [tokenize(review) for review in X_test]

vocabulary = {
    token: i for i, token in enumerate(sorted({t for r in X_train_tokens for t in r}))
}

print(f"Vocabulary size:    {len(vocabulary)}")

X_train_matrix = vectorize(X_train_tokens, vocabulary)
X_val_matrix = vectorize(X_val_tokens, vocabulary)
X_test_matrix = vectorize(X_test_tokens, vocabulary)

print(f"Train matrix shape: {X_train_matrix.shape}")
print(f"Val. matrix shape:  {X_val_matrix.shape}")
print(f"Test matrix shape:  {X_test_matrix.shape}")

lr_model = LogisticRegression(max_iter=1000).fit(X_train_matrix, y_train)

accuracy = lr_model.score(X_val_matrix, y_val)
y_pred = lr_model.predict(X_val_matrix)

print(f"LR model accuracy:  {accuracy:.2%}", end="\n\n")
print(classification_report(y_val, y_pred, target_names=["neg.", "pos."], digits=4))
