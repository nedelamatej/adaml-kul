# [ADAML] Advanced Data Analysis and Machine Learning
#         Exploratory Analysis
#
# Lappeenranta-Lahti University of Technology
# School of Engineering Science
#
# Name: exploratory_analysis.py
# Aut.: Moriom Akter
#       Matej Nedela
#       Monowarul Sabbir
# Date: 29/11/2026
# Ver.: 1.0

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset

ds = load_dataset("PolyAI/banking77")

train_texts = ds["train"]["text"]
train_labels = ds["train"]["label"]

names = np.array(ds["train"].features["label"].names)

counts = np.bincount(train_labels, minlength=len(names))

sorted_indices = np.argsort(counts)[::-1]
sorted_counts = counts[sorted_indices]
sorted_names = names[sorted_indices]

plt.figure(figsize=(12, 4.5))

plt.axhline(sorted_counts.mean(), color="tab:red", linestyle="--",  linewidth=1.5, label=f"Mean = {sorted_counts.mean():.0f} samples")  # fmt: off

plt.bar(range(len(sorted_counts)), sorted_counts)

plt.ylabel("Number of samples")

plt.xticks(
    ticks=range(0, len(sorted_names), 5),
    labels=[sorted_names[i] for i in range(0, len(sorted_names), 5)],
    rotation=45,
    ha="right",
    rotation_mode="anchor",
    fontsize=8,
)

plt.legend()

plt.subplots_adjust(left=0.075, right=0.975, bottom=0.30, top=0.95)
plt.savefig("figs/class_counts.svg")

word_lengths = np.array([len(text.lower().split()) for text in train_texts])

plt.figure(figsize=(12, 4))

plt.axvline(np.median(word_lengths), color="tab:red", linestyle="--", linewidth=1.5, label=f"Median = {np.median(word_lengths):.0f} words")  # fmt: off
plt.axvline(np.percentile(word_lengths, 95), color="tab:green", linestyle="--",  linewidth=1.5, label=f"95th pct = {np.percentile(word_lengths, 95):.0f} words")  # fmt: off

plt.hist(
    word_lengths,
    bins=range(1, int(word_lengths.max()) + 2),
    edgecolor="white",
    alpha=0.9,
)

plt.xlabel("Number of words")
plt.ylabel("Number of queries")

plt.legend()

plt.subplots_adjust(left=0.075, right=0.975, bottom=0.15, top=0.95)
plt.savefig("figs/query_lengths.svg")

stopwords = {"the", "a", "an", "to", "i", "my", "is", "it", "for", "of", "in", "on", "do", "can", "me", "what", "why", "how", "and", "or", "with", "be", "have", "this", "that", "not", "did", "get", "card", "money", "account", "payment"}  # fmt: off


def top_words(texts, n=12, filter_stops=True):
    counter = Counter()

    for text in texts:
        for word in text.lower().split():
            cleaned = word.strip(".,!?\"'()[]{}:;")

            if not cleaned:
                continue

            if filter_stops and cleaned in stopwords:
                continue

            counter[cleaned] += 1

    return counter.most_common(n)


overall_top = top_words(train_texts, n=12, filter_stops=True)

sample_intent_name = names[0]
sample_intent_texts = [t for t, lbl in zip(train_texts, train_labels) if lbl == 0]

intent_top = top_words(sample_intent_texts, n=12, filter_stops=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

words_all, freqs_all = zip(*overall_top[::-1])
axes[0].barh(words_all, freqs_all)
axes[0].set_title("Top 12 Non-Stop Words")
axes[0].set_xlabel("Frequency")

words_intent, freqs_intent = zip(*intent_top[::-1])
axes[1].barh(words_intent, freqs_intent)
axes[1].set_title(f"Top 12 Words in Intent: '{sample_intent_name}'")
axes[1].set_xlabel("Frequency")

plt.subplots_adjust(left=0.075, right=0.975, bottom=0.15, top=0.95)
plt.savefig("figs/top_words.svg")
