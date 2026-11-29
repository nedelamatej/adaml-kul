# [ADAML] Advanced Data Analysis and Machine Learning
#         Pre-trained Classifier
#
# Lappeenranta-Lahti University of Technology
# School of Engineering Science
#
# Name: pretrained_classifier.py
# Aut.: Moriom Akter
#       Matej Nedela
#       Monowarul Sabbir
# Date: 29/11/2026
# Ver.: 1.0

import os

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

configurations = [
    (
        "HEAD ONLY",
        [
            "classifier",
            "pre_classifier",
        ],
        5e-3,
    ),
    (
        "HEAD AND 1 LAST LAYER",
        [
            "classifier",
            "pre_classifier",
            "distilbert.transformer.layer.5.",
        ],
        5e-5,
    ),
    (
        "HEAD AND 2 LAST LAYERS",
        [
            "classifier",
            "pre_classifier",
            "distilbert.transformer.layer.5.",
            "distilbert.transformer.layer.4.",
        ],
        5e-5,
    ),
    (
        "FULL NETWORK",
        [""],
        5e-5,
    ),
]

device = "mps" if torch.backends.mps.is_available() else "cpu"

ds = load_dataset("PolyAI/banking77")

X_full = ds["train"]["text"]
y_full = np.array(ds["train"]["label"])

X_test = ds["test"]["text"]
y_test = np.array(ds["test"]["label"])

X_train, _, y_train, _ = train_test_split(
    X_full, y_full, test_size=0.2, stratify=y_full, random_state=42
)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

train_encoded, test_encoded = (
    tokenizer(
        list(X_train),
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt",
    ),
    tokenizer(
        list(X_test),
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt",
    ),
)

y_train = torch.tensor(y_train)
y_test = torch.tensor(y_test)

results = []

for name, layers, learning_rate in configurations:
    print(name)

    torch.manual_seed(42)

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=77,
        attn_implementation="eager",
    ).to(device)

    for param_name, param in model.named_parameters():
        param.requires_grad = param_name.startswith(tuple(layers))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
    )

    weights = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"- weights:          {weights}")

    for epoch in range(3):
        model.train()

        for idx in torch.randperm(len(y_train)).split(32):
            loss = model(
                input_ids=train_encoded["input_ids"][idx].to(device),
                attention_mask=train_encoded["attention_mask"][idx].to(device),
                labels=y_train[idx].to(device),
            ).loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"- epoch [{epoch + 1}/3] loss: {loss.item():.4f}")

    model.eval()

    y_pred = []

    with torch.no_grad():
        for idx in torch.arange(len(y_test)).split(32):
            logits = model(
                input_ids=test_encoded["input_ids"][idx].to(device),
                attention_mask=test_encoded["attention_mask"][idx].to(device),
            ).logits

            y_pred.append(logits.argmax(dim=-1).cpu())

    y_pred = torch.cat(y_pred)

    test_accuracy = accuracy_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"- test accuracy:    {test_accuracy:.2%}")
    print(f"- test F1:          {test_f1:.4f}")

    results.append(
        {"name": name, "weights": weights, "accuracy": test_accuracy, "f1": test_f1}
    )

    print()

weights = np.array([r["weights"] for r in results])
accuracies = np.array([r["accuracy"] for r in results])

plt.figure(figsize=(12, 4))
plt.axis((1e5, 1e8, 0.5, 1.0))
plt.grid(alpha=0.5)

plt.xscale("log")

plt.plot(weights, accuracies, "o-")

for i, r in enumerate(results):
    plt.annotate(
        r["name"].lower(),
        (r["weights"], r["accuracy"]),
        xytext=(0, -8) if i == 0 else (0, 8),
        textcoords="offset points",
        ha="center",
        va="top" if i == 0 else "bottom",
    )

plt.xlabel("Number of trained weights")
plt.ylabel("Test accuracy")

plt.subplots_adjust(left=0.075, right=0.975, bottom=0.15, top=0.95)
plt.savefig("figs/pareto_frontier.svg")
