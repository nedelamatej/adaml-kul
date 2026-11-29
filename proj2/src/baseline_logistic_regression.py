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
# Date: 29/11/2026
# Ver.: 2.0

import argparse
import re
from collections import Counter

import contractions
import matplotlib.pyplot as plt
import nltk
import numpy as np
from datasets import load_dataset
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from scipy.sparse import csr_matrix
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from umap import UMAP

DATASETS = {
    "imdb": "stanfordnlp/imdb",
    "banking77": "PolyAI/banking77",
}

parser = argparse.ArgumentParser(description="Baseline Logistic Regression")
parser.add_argument("dataset", choices=DATASETS)
args = parser.parse_args()

ds = load_dataset(DATASETS[args.dataset])
label_names = ds["train"].features["label"].names

nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

X_full = ds["train"]["text"]
y_full = np.array(ds["train"]["label"])

X_test = ds["test"]["text"]
y_test = np.array(ds["test"]["label"])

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


def vectorize(reviews: np.ndarray, vocabulary: dict[str, int]) -> csr_matrix:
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


X_train_tokens = np.array([tokenize(review) for review in X_train], dtype=object)
X_val_tokens = np.array([tokenize(review) for review in X_val], dtype=object)
X_test_tokens = np.array([tokenize(review) for review in X_test], dtype=object)

vocabulary = {
    token: i for i, token in enumerate(sorted({t for r in X_train_tokens for t in r}))
}

print(f"Vocabulary size:        {len(vocabulary)}")

X_train_matrix = vectorize(X_train_tokens, vocabulary)
X_val_matrix = vectorize(X_val_tokens, vocabulary)
X_test_matrix = vectorize(X_test_tokens, vocabulary)

print(f"Train matrix shape:     {X_train_matrix.shape}")
print(f"Val. matrix shape:      {X_val_matrix.shape}")
print(f"Test matrix shape:      {X_test_matrix.shape}")

lr_model = LogisticRegression(max_iter=1000).fit(X_train_matrix, y_train)

val_accuracy = lr_model.score(X_val_matrix, y_val)
test_accuracy = lr_model.score(X_test_matrix, y_test)

print(f"LR model val. accuracy: {val_accuracy:.2%}")
print(f"LR model test accuracy: {test_accuracy:.2%}")

print()
print("Val.:")

y_val_pred = lr_model.predict(X_val_matrix)
print(classification_report(y_val, y_val_pred, target_names=label_names, digits=4))

print()
print("Test:")

y_test_pred = lr_model.predict(X_test_matrix)
print(classification_report(y_test, y_test_pred, target_names=label_names, digits=4))

if args.dataset == "imdb":
    # Review lengths graph

    lengths = np.array([len(review.split()) for review in X_train])

    x = np.linspace(0, 1000, 500)

    plt.figure(figsize=(12, 3))
    plt.axis((0, 1000, 0, 0.006))
    plt.grid(alpha=0.5)

    plt.plot(
        x, gaussian_kde(lengths[y_train == 0])(x), color="tab:red", label="Negative"
    )
    plt.plot(
        x, gaussian_kde(lengths[y_train == 1])(x), color="tab:green", label="Positive"
    )

    plt.xlabel("Review length [words]")
    plt.ylabel("Density")
    plt.legend()

    plt.subplots_adjust(left=0.075, right=0.975, bottom=0.175, top=0.95)
    plt.savefig("figs/review_lengths.svg")

    # Dimensionality reduction graph

    sample = np.random.default_rng(42).choice(len(y_train), size=3000, replace=False)

    X_sample = TfidfTransformer().fit_transform(X_train_matrix[sample])
    X_sample = TruncatedSVD(n_components=50, random_state=42).fit_transform(X_sample)

    pca = PCA()
    X_pca = np.asarray(pca.fit_transform(X_sample))

    umap = UMAP(n_neighbors=32, random_state=42, compatibility_layout=True)
    X_umap = np.asarray(umap.fit_transform(X_sample))

    colors = np.where(y_train[sample] == 1, "tab:green", "tab:red")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    ax[0].axis((-0.2, 0.5, -0.4, 0.3))
    ax[0].grid(alpha=0.5)
    ax[0].scatter(X_pca[:, 0], X_pca[:, 1], s=4, c=colors, alpha=0.5)
    ax[0].set_title("Principal Component Analysis (PCA)")
    ax[0].set_xlabel(f"Principal component 1 ({pca.explained_variance_ratio_[0]:.2%})")
    ax[0].set_ylabel(f"Principal component 2 ({pca.explained_variance_ratio_[1]:.2%})")

    ax[1].axis((7, 14, 0, 7))
    ax[1].grid(alpha=0.5)
    ax[1].scatter(X_umap[:, 0], X_umap[:, 1], s=4, c=colors, alpha=0.5)
    ax[1].set_title("Uniform Manifold Approximation and Projection (UMAP)")
    ax[1].set_xlabel("UMAP dimension 1")
    ax[1].set_ylabel("UMAP dimension 2")

    ax[0].scatter([], [], color="tab:red", label="Negative")
    ax[0].scatter([], [], color="tab:green", label="Positive")
    ax[0].legend(loc="lower right")

    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.125, top=0.925)
    fig.savefig("figs/dimensionality_reduction.png", dpi=300)

    # Distinctive words graph

    neg = Counter(t for r in X_train_tokens[y_train == 0] for t in set(r))
    pos = Counter(t for r in X_train_tokens[y_train == 1] for t in set(r))

    words = np.array([w for w in neg | pos if neg[w] + pos[w] >= 0.01 * len(y_train)])
    ratios = np.array([np.log((pos[w] + 1) / (neg[w] + 1)) for w in words])

    idx = np.argsort(ratios)
    top = np.concatenate([idx[:15], idx[-15:]])

    plt.figure(figsize=(12, 3.25))
    plt.axis((-0.5, 29.5, -2.5, 2.5))
    plt.grid(alpha=0.5, axis="y")

    plt.axhline(0, color="black", alpha=0.5)

    plt.bar(
        range(30), ratios[top], color=np.where(ratios[top] > 0, "tab:green", "tab:red")
    )

    plt.xticks(
        range(30), words[top].tolist(), ha="right", rotation=45, rotation_mode="anchor"
    )

    plt.ylabel("Log ratio")

    plt.subplots_adjust(left=0.075, right=0.975, bottom=0.3, top=0.95)
    plt.savefig("figs/distinctive_words.svg")

    # Coefficients graph

    words = np.array(list(vocabulary))
    coefs = lr_model.coef_[0]

    idx = np.argsort(coefs)
    top = np.concatenate([idx[:15], idx[-15:]])

    plt.figure(figsize=(12, 3.25))
    plt.axis((-0.5, 29.5, -2.5, 2.5))
    plt.grid(alpha=0.5, axis="y")

    plt.axhline(0, color="black", alpha=0.5)

    plt.bar(
        range(30), coefs[top], color=np.where(coefs[top] > 0, "tab:green", "tab:red")
    )

    plt.xticks(
        range(30), words[top].tolist(), ha="right", rotation=45, rotation_mode="anchor"
    )

    plt.ylabel("Coefficient")

    plt.subplots_adjust(left=0.075, right=0.975, bottom=0.3, top=0.95)
    plt.savefig("figs/coefficients.svg")

    # Confusion matrix graph

    plt.figure(figsize=(12, 3))

    ConfusionMatrixDisplay.from_predictions(
        y_val,
        y_val_pred,
        display_labels=["Negative", "Positive"],
        cmap="Greys",
        colorbar=False,
        im_kw={"aspect": "auto"},
        text_kw={"fontsize": 15},
        ax=plt.gca(),
    )

    plt.yticks(rotation=90, va="center")

    plt.subplots_adjust(left=0.075, right=0.975, bottom=0.175, top=0.95)
    plt.savefig("figs/confusion_matrix.svg")
