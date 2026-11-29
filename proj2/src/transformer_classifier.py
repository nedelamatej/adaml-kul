# [ADAML] Advanced Data Analysis and Machine Learning
#         Transformer Classifier
#
# Lappeenranta-Lahti University of Technology
# School of Engineering Science
#
# Name: transformer_classifier.py
# Aut.: Moriom Akter
#       Matej Nedela
#       Monowarul Sabbir
# Date: 29/11/2026
# Ver.: 1.0

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(42)

DATASETS = {
    "imdb": "stanfordnlp/imdb",
    "banking77": "PolyAI/banking77",
}

parser = argparse.ArgumentParser(description="Transformer Classifier")
parser.add_argument("dataset", choices=DATASETS)
args = parser.parse_args()

ds = load_dataset(DATASETS[args.dataset])
label_names = ds["train"].features["label"].names

X_full = ds["train"]["text"]
y_full = np.array(ds["train"]["label"])

X_test = ds["test"]["text"]
y_test = np.array(ds["test"]["label"])

X_train, X_val, y_train, y_val = train_test_split(
    X_full, y_full, test_size=0.2, stratify=y_full, random_state=42
)

max_vocab = 20000
max_len = 300

word_counts = {}

for text in X_train:
    for word in text.lower().split():
        word_counts[word] = word_counts.get(word, 0) + 1

sorted_words = sorted(word_counts.items(), key=lambda item: item[1], reverse=True)

vocab = {"<PAD>": 0, "<UNK>": 1}

for word, count in sorted_words[: max_vocab - 2]:
    vocab[word] = len(vocab)


def encode_text(text, vocab=vocab, max_len=max_len):
    tokens = text.lower().split()

    ids = [vocab.get(word, vocab["<UNK>"]) for word in tokens]
    ids = ids[:max_len]

    if len(ids) < max_len:
        ids = ids + [vocab["<PAD>"]] * (max_len - len(ids))

    return ids


# Tranformer Model Components


class InputEmbeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    pe: torch.Tensor

    def __init__(self, d_model: int, seq_len: int, dropout: float = 0.1):
        super().__init__()

        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(seq_len, d_model)

        # (seq_len, 1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # (1, seq_len, d_model)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]

        return self.dropout(x)


class LayerNormalization(nn.Module):
    def __init__(self, features: int, eps: float = 1e-6):
        super().__init__()

        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)

        return self.alpha * (x - mean) / (std + self.eps) + self.bias


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear_2(self.dropout(F.relu(self.linear_1(x))))


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float = 0.1):
        super().__init__()

        assert d_model % h == 0, "d_model is not divisible by h"

        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.attention_scores = None

    @staticmethod
    def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
        d_k = query.shape[-1]

        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)

        if dropout is not None:
            attn_weights = dropout(attn_weights)

        output = torch.matmul(attn_weights, value)

        return output, attn_weights

    def forward(self, q, k, v, mask=None):
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        batch_size = query.shape[0]

        # (batch, seq_len, d_model) -> (batch, h, seq_len, d_k)
        query = query.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        key = key.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        value = value.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)

        if mask is not None:
            # (batch, 1, 1, seq_len)
            mask = mask.unsqueeze(1)

        x, self.attention_scores = self.scaled_dot_product_attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # (batch, h, seq_len, d_k) -> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)

        return self.w_o(x)


class ResidualConnection(nn.Module):
    def __init__(self, features: int, dropout: float = 0.1):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock(nn.Module):
    def __init__(
        self,
        features: int,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList(
            [
                ResidualConnection(features, dropout),
                ResidualConnection(features, dropout),
            ]
        )

    def forward(self, x, mask):
        x = self.residual_connections[0](
            x, lambda x: self.self_attention_block(x, x, x, mask)
        )

        x = self.residual_connections[1](x, self.feed_forward_block)

        return x


class Encoder(nn.Module):
    def __init__(self, features: int, layers: nn.ModuleList):
        super().__init__()

        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        num_classes: int,
        d_model: int = 64,
        d_ff: int = 128,
        h: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()

        self.pad_idx = pad_idx
        self.src_embed = InputEmbeddings(d_model, vocab_size)
        self.src_pos = PositionalEncoding(d_model, seq_len, dropout)

        encoder_blocks = nn.ModuleList(
            [
                EncoderBlock(
                    d_model,
                    MultiHeadAttentionBlock(d_model, h, dropout),
                    FeedForwardBlock(d_model, d_ff, dropout),
                    dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.encoder = Encoder(d_model, encoder_blocks)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # (batch, 1, seq_len)
        mask = (x != self.pad_idx).unsqueeze(1)

        x_emb = self.src_pos(self.src_embed(x))

        # (batch, seq_len, d_model)
        encoded = self.encoder(x_emb, mask)

        valid_mask = (x != self.pad_idx).unsqueeze(-1).float()

        pooled = (encoded * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(
            min=1.0
        )

        return self.classifier(pooled)


# Training & Evaluation Loop


X_train_encoded = torch.tensor([encode_text(t) for t in X_train], dtype=torch.long)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

X_test_encoded = torch.tensor([encode_text(t) for t in X_test], dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

model = TransformerClassifier(
    vocab_size=len(vocab), seq_len=max_len, num_classes=len(label_names)
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 20 if args.dataset == "banking77" else 5
batch_size = 64


def evaluate_accuracy(model, x_data, y_data, batch_size=128):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for start in range(0, len(x_data), batch_size):
            end = start + batch_size

            batch_x = x_data[start:end]
            batch_y = y_data[start:end]

            logits = model(batch_x)
            preds = logits.argmax(dim=-1)

            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

    return correct / total


for epoch in range(1, num_epochs + 1):
    model.train()

    total_loss = 0.0
    num_batches = 0

    perm = torch.randperm(len(X_train_encoded))

    X_shuffled = X_train_encoded[perm]
    y_shuffled = y_train_tensor[perm]

    for start in range(0, len(X_shuffled), batch_size):
        end = start + batch_size

        batch_x = X_shuffled[start:end]
        batch_y = y_shuffled[start:end]

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = F.cross_entropy(logits, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / num_batches
    test_acc = evaluate_accuracy(model, X_test_encoded, y_test_tensor)

    print(
        f"Epoch [{epoch}/{num_epochs}] - Train Loss: {avg_loss:.4f} - Test Acc.: {test_acc * 100:.2f}%"
    )
