// [ADAML] Advanced Data Analysis and Machine Learning
//         Project 2
//
// Lappeenranta-Lahti University of Technology
// School of Engineering Science
//
// Name: proj2.typ
// Aut.: Moriom Akter
//       Matej Nedela
//       Monowarul Sabbir
// Date: 13/12/2026
// Ver.: 1.0

#set text(size: 9.5pt)
#set page(margin: 1.25cm)

#set document(
  title: "Advanced Data Analysis and Machine Learning (Project 2)",
  author: ("Moriom Akter", "Matěj Neděla", "Monowarul Sabbir"),
  date: datetime(year: 2026, month: 12, day: 13),
)

#context align(center)[
  #block[#text(weight: 700, 1.6em, document.title)]
  #v(-1em * 2/3)
  #block[#text(weight: 500, 1.0em, fill: black.lighten(33%))[--- *IMDb movie-review sentiment classification* (group F) ---]]
  #v(-1em * 1/3)
  #block[#text(weight: 500, 1.0em, document.author.join(", "))]
  #v(+1em * 1/2)
]

#set table(
  fill: (_, y) => if calc.rem(y, 2) == 0 { black.lighten(95%) },
  stroke: (x, y) => if x != 0 and y != 0 { (left: 0.05em + black, top: 0.05em + black) } else if x != 0 { (left: 0.05em + black) } else if y != 0 { (top: 0.05em + black) },
)

= Introduction

In modern machine learning and natural language processing, text is typically vectorized with ready-made tools such as `CountVectorizer` or `TfidfVectorizer` from the scikit-learn library. While convenient, they hide the individual steps of text processing. In this project, the bag-of-words representation is therefore implemented manually to make each step of the pipeline explicit.

The main objective of this project is to use the IMDb review dataset, provided by Stanford NLP via Hugging Face, and build a pipeline with a baseline logistic regression for analyzing the reviews of movies, train the model and evaluate its accuracy. Since this problem describes the movie reviews and tries to predict their sentiment (i.e., negative or positive), it is a binary classification problem. In the given IMDb dataset, there are 25 000 reviews for training data and 25 000 reviews for test data. Both subsets are balanced across the sentiment classes. The training data are further split in a stratified fashion into a train subset (20 000 reviews) and a validation subset (5 000 reviews), while the test data are kept aside for later comparison of models.

= Data Pipeline Architecture

Machine learning models cannot understand natural language and therefore require numerical input. The raw text has to be converted into a numerical matrix first. The pipeline from raw text to a trained model consists of six steps, summarized in @tab:data_pipeline_architecture.

#figure(
  table(
    columns: (1fr, 6fr, 6fr, 3fr),
    align: (center, left, left, left),
    [*Step*], [*Process*], [*Output*], [*Tools*],
    [1], [Text preprocessing and tokenization], [List of tokens for each review], [NLTK, contractions],
    [2], [Vocabulary building], [Mapping of each unique token to an ID], [Python dictionary],
    [3], [Token-to-ID conversion], [List of token IDs for each review], [Python dictionary],
    [4], [Counting of token occurrences], [Row, column and count arrays], [NumPy],
    [5], [Sparse matrix construction], [Sparse bag-of-words matrix], [SciPy],
    [6], [Model training and evaluation], [Trained model and predictions], [scikit-learn],
  ),
  caption: [Data pipeline architecture.],
) <tab:data_pipeline_architecture>

*Step 1:* In the first step, HTML tags (e.g., `<br />`) are removed, all words are converted to lower case to avoid any anomaly and contractions are expanded (e.g., "don't" to "do not"). Thereafter, every single review is tokenized, and punctuation and stopwords are eliminated, as the stopwords do not make any significant impact on the model decision. However, negations (i.e., "no", "nor" and "not") are kept, as they are important for the sentiment.

Initially, the words of each review are kept in a 1D list. Eventually, the lists of all reviews are stored together (list of lists). For a sample of 3 reviews, it would look like below:

```python
X_train_tokens = [
    ['love', 'movie', 'great', 'movie'], # review 1
    ['bad', 'film', 'hate'],             # review 2
    ['movie', 'okay', 'love', 'actor'],  # review 3
]
```

*Step 2:* To build a mathematical matrix, it is necessary to know all unique words in the train subset. These words are sorted alphabetically and form the vocabulary, in which each word is associated with an ID, i.e., the index of its column in the matrix. For the sample above, it would look as follows:

```python
vocabulary = {'actor': 0, 'bad': 1, 'film': 2, 'great': 3, 'hate': 4, 'love': 5, 'movie': 6, 'okay': 7}
```

*Step 3:* Now that the vocabulary has been built, the next job is to replace the words of each review with their ID numbers. Words that are not in the vocabulary are skipped.

*Step 4 & 5:* In the bag-of-words (BoW) model, each row represents a review and each column represents a word. The number of occurrences of a word in a particular review is stored in the corresponding position. In this step, using a dense matrix was very difficult because having 20 000 reviews and 66 676 unique words makes the number of cells over 1.3 billion, which requires a huge amount of memory.

In place of a dense matrix, a compressed sparse row (CSR) matrix has been used here. It only saves the values of non-zero positions and overlooks the zero values in the cells. Thus, it can save a lot of memory and is also computationally faster than the dense matrix. So, 3 parallel lists are created, i.e., rows (review index), columns (word ID) and data (number of occurrences). Lastly, these 3 lists are used to construct the complete sparse matrix.

*Step 6:* For training the model, logistic regression has been used. It takes the sparse matrix directly as input. The model is fitted with the sparse matrix of the train subset and evaluated on the validation subset.

While processing the validation and test subsets, the exact same methodology has been followed as for the train subset. However, to prevent data leakage, the vocabulary is built from the train subset only. This makes sure that the model learns its weights only from the training data.

= Exploratory Analysis

As has been already mentioned, the dataset contains IMDb reviews with their corresponding sentiment. The train subset has 20 000 reviews, the validation subset has 5 000 reviews and the test subset has 25 000 reviews, while the sentiment classes are balanced across all of the subsets. Further investigation into the dataset is provided in @fig:review_lengths, where it can be seen that the length of the reviews (in words) is roughly the same for both classes, with most of the reviews having between 100 and 200 words. The length of a review therefore provides little information about its sentiment.

#figure(
  image("figs/review_lengths.svg"),
  caption: [Kernel density estimate of the review lengths grouped by sentiment.],
) <fig:review_lengths>

Furthermore, taking a look at the 15 most distinctive words of each sentiment in @fig:distinctive_words shows a clear association between individual words and the sentiment of a review, e.g., "waste", "pointless" and "laughable" for negative reviews and "wonderfully", "beautifully" and "superb" for positive ones.

#figure(
  image("figs/distinctive_words.svg"),
  caption: [The 15 most distinctive words of each sentiment, measured by the log ratio of document frequencies.],
) <fig:distinctive_words>

To visualize the high-dimensional bag-of-words representation, a random sample of 3 000 reviews from the train subset is transformed using TF-IDF, reduced to 50 dimensions by truncated singular value decomposition (SVD) and projected into two dimensions using principal component analysis (PCA) and uniform manifold approximation and projection (UMAP), as shown in @fig:dimensionality_reduction. Together, the first two principal components explain only 12 % of the total variance. In both projections, the classes are only partially separated, with a large overlap between them. This suggests that the sentiment cannot be clearly separated in just a few dimensions, and a supervised model, such as logistic regression, is therefore needed.

#figure(
  image("figs/dimensionality_reduction.png"),
  caption: [Projections of the train subset sample (3 000 reviews) using PCA and UMAP grouped by sentiment.],
) <fig:dimensionality_reduction>

= Results

The logistic regression model is trained on the train subset with the default settings and evaluated on the validation subset. The model achieves an accuracy of 88.20 % (4 410 out of 5 000 reviews), with the classification metrics summarized in @tab:metrics.

#figure(
  table(
    columns: (2fr, 2fr, 2fr, 2fr, 8fr),
    align: (left, right, right, right, left),
    [*Sentiment*], [*Precision*], [*Recall*], [*$F_1$ score*], [*Reviews*],
    [_Negative_], [0.89], [0.87], [0.88], [2 500],
    [_Positive_], [0.87], [0.89], [0.88], [2 500],
  ),
  caption: [Classification metrics of the logistic regression model on the validation subset.],
) <tab:metrics>

The errors are nearly symmetric, with 322 negative reviews wrongly classified as positive and 268 positive reviews wrongly classified as negative, as shown in the confusion matrix in @fig:confusion_matrix.

#figure(
  image("figs/confusion_matrix.svg"),
  caption: [Confusion matrix of the logistic regression model on the validation subset.],
) <fig:confusion_matrix>

The 15 most negative and 15 most positive coefficients of the model are shown in @fig:coefficients. Most of them agree with the distinctive words in @fig:distinctive_words, e.g., "worst", "waste" and "awful" for negative reviews and "wonderfully", "superb" and "excellent" for positive ones. However, some of the coefficients belong to names, such as "britney" or "baldwin", which are related to particular movies rather than to the sentiment itself. Since the validation subset contains reviews of the same movies as the train subset, the results may be slightly optimistic.

#figure(
  image("figs/coefficients.svg"),
  caption: [The 15 most negative and 15 most positive coefficients of the logistic regression model.],
) <fig:coefficients>

= IMDb dataset

== Purpose and Objective

In this week our first task was to train a transformer model with the IMDb dataset from the last week and compare the result with the outcome we had in last week with baseline (logistic regression) model.

We build the encoder-based transformer model and loaded the exactly same IMDb dataset that we used last week. During the training we used few parameters to make the transformer model lightweight and fast. We set the vector size to 64 and length of feedforward to 128. In our model we used 4 attention heads and 2 encoder layers. Max length of each review has been considered 200 or 300 and after passing all layers, the final class has been decided by taking masked mean pooling. In last week, for logistic regression model, we used lowercase, tokenization, alphabetic filtering and after dropping out English stop words a CSR matrix was created of 66 676 words.

== Comparison of the Obtained Results

#figure(
  table(
    columns: (1fr, 1fr, 2fr, 1fr),
    align: (left, left, left, left),
    [*Model and Settings*], [*Vocab / Feature*], [*Epoch / Steps*], [*Test Accuracy*],
    [Logistic regression], [66 676 words], [`max_iter` = 1000], [86.21 %],
    [Transformer (setting 1)], [`max_vocab` = 65 000 \ `max_len` = 200], [3 epochs (Loss 0.5831 #sym.arrow 0.3191)], [82.49 %],
    [Transformer (setting 2)], [`max_vocab` = 20 000 \ `max_len` = 200], [5 epochs (Loss 0.5878 #sym.arrow 0.2375)], [83.24 %],
    [Transformer (setting 3)], [`max_vocab` = 20 000 \ `max_len` = 300], [5 epochs (Loss 0.5799 #sym.arrow 0.2187)], [84.48 %],
  ),
  caption: [Comparison of the obtained results on the IMDb dataset.],
)

== Performance Analysis

In our analysis, baseline model (logistic regression) demonstrated slightly better result over the transformer model. Both the models had different architectures which made these models to obtain different results:

- *Different token set and different amount of text:* logistic regression uses tokenization, filters words, removes stop words and keeps all the unique words across the all review length. While transformer, keeps both the stop words and punctuation words and caps every review at a particular length.

- *Masked mean pooling technique:* transformer makes averages of the entire review to make the vector, which may lower the strong sentiment of the whole review and only two layers trained for only 3-5 epochs might have limit the accuracy of the transformer model.

- *Bag-of-words of logistic regression:* bag-of-words technique worked fairly well with the baseline, because IMDb has often high polarity sentiment words (like boring, good, nice, brilliant etc.) and logistic regression directly assigns linear weight to all the words on 20 000 train example.

Lastly, we can say that, even increasing the `max_len` to 300 hasn't helped that much to improve accuracy for transformer model. As a matter of fact, in the last epoch it showed a little tendency of overfitting which helps us to make a conclusion that baseline model performed better in IMDb dataset.

== Output of Four Different Models with Different Settings

_Transformer Classifier (`max_vocab` = 65000, `max_len` = 200):_

```
Epoch [1/3] - Train Loss: 0.5831 - Test Acc.: 75.45%
Epoch [2/3] - Train Loss: 0.4144 - Test Acc.: 79.92%
Epoch [3/3] - Train Loss: 0.3191 - Test Acc.: 82.49%
```

_Transformer Classifier (`max_vocab` = 20000, `max_len` = 200):_

```
Epoch [1/5] - Train Loss: 0.5878 - Test Acc.: 77.10%
Epoch [2/5] - Train Loss: 0.4175 - Test Acc.: 81.02%
Epoch [3/5] - Train Loss: 0.3352 - Test Acc.: 82.79%
Epoch [4/5] - Train Loss: 0.2853 - Test Acc.: 83.16%
Epoch [5/5] - Train Loss: 0.2375 - Test Acc.: 83.24%
```

_Transformer Classifier (`max_vocab` = 20000, `max_len` = 300):_

```
Epoch [1/5] - Train Loss: 0.5799 - Test Acc.: 78.84%
Epoch [2/5] - Train Loss: 0.3968 - Test Acc.: 83.22%
Epoch [3/5] - Train Loss: 0.3174 - Test Acc.: 84.56%
Epoch [4/5] - Train Loss: 0.2611 - Test Acc.: 85.15%
Epoch [5/5] - Train Loss: 0.2187 - Test Acc.: 84.48%
```

_Baseline Logistic Regression (`max_iter` = 1000):_

```
Vocabulary size:        66676
Train matrix shape:     (20000, 66676)
Val. matrix shape:      (5000, 66676)
Test matrix shape:      (25000, 66676)
LR model val. accuracy: 88.20%
LR model test accuracy: 86.21%
```

= Banking77 dataset

== Purpose and Objective

Our second task for this week was to apply the same encoder-based transformer that we used for the first task to a new multi-class classification dataset `banking77`. Then we were asked to compare the performance of this transformer with the performance of our baseline model (logistic regression). In the Banking77 dataset, we had 8 002 training samples and 3 080 test samples with 77 distinct customer banking intent classes. For doing this task, we set the embedding size `d_model` to 64, the feedforward dimension was set to 128. In addition, we used 2 layers, 4 attention heads, 300 as a maximum sequence length with 20 000 maximum vocabularies. We used a masked mean pooling across valid tokens before a 77-class linear output layer. For the baseline logistic regression model where the maximum iteration was 1 000, we applied lowercasing, word tokenization, alphabetic filtering and English stop words removal to structure a sparse CSR matrix of 1 988 unique words. As the final visualized comparison, we visualized the dataset's class distribution, query length distribution, and top word frequencies to explain difference of the performance between two models.

== Comparison of the Obtained Results

#figure(
  table(
    columns: (1fr, 1fr, 2fr, 1fr),
    align: (left, left, left, left),
    [*Model and Settings*], [*Vocab / Feature*], [*Epoch / Steps*], [*Test Accuracy*],
    [Logistic regression], [1 988 words], [`max_iter` = 1000], [86.49 %],
    [Transformer], [`max_vocab` = 20 000 \ `max_len` = 300], [20 epochs (Loss 4.1696 #sym.arrow 0.2814)], [79.61 %],
  ),
  caption: [Comparison of the obtained results on the Banking77 dataset.],
)

== Performance Analysis and Dataset Visualization

In the findings on our IMDb dataset for task 1, we also got higher accuracy (86.21 %) for baseline model than the transformer one. Similarly, in this task while working on `banking77` dataset, we got the performance accuracy for logistic regression model better than the transformer model. After visualization, now we can clearly state why this performance difference has been occurred.

- *Class counts across 77 intents (few examples across many classes):* the class distribution chart shows a mean of 130 examples per class (for some smaller classes, only around 35 to 60 examples) whereas the 10 003 are split across 77 different intent classes. However, a transformer needs much more data for training purpose to properly separate 77 classes. On the other hand, logistic regression model works reliably well on the smaller dataset as well.

#figure(
  image("figs/class_counts.svg"),
  caption: [Class counts across 77 intents on the Banking77 dataset.],
)

- *Query lengths distribution (short queries):* most of the "Customer Banking Questions" are very short. Median is 10 here, that means half of them only consist of 10 or less words and 95 % of the queries have at most 29 words. Since we defined the `max_len` as 300, the transformer pads every input to `max_len`. Although the padding is masked and does not affect the result, such short queries give a small 2-layer transformer very little word order to learn from.

#figure(
  image("figs/query_lengths.svg"),
  caption: [Query lengths distribution on the Banking77 dataset.],
)

- *Clear keywords vs average tokens:* Most of the banking intents depend on fewer clear action keywords for example, `activate_my_card`, words like activate, new, activation, activating appear most. In the case of the baseline model, it counts those exact keywords and gives them a strong weight. On the other hand, transformer does the average of all words in the query using "masked mean pooling" that lower the strength of single keywords.

#figure(
  image("figs/top_words.svg"),
  caption: [The most frequent words overall and in the intent `activate_my_card`.],
)

= Pre-trained Transformer

Finally, a pre-trained model was fine-tuned using transfer learning. The task was carried out on the Banking77 dataset, using the same stratified split as for the other models. The `distilbert-base-uncased` model from Hugging Face was chosen. It is a smaller, distilled version of BERT with 6 transformer layers, each with a hidden size of 768, and 66 million parameters in total. The model is pre-trained on lower-cased English text. A new classification head with 77 outputs (`pre_classifier` and `classifier` layers) is added on top of the model and initialized randomly.

The queries are tokenized with the tokenizer of the pre-trained model and padded or truncated to 64 tokens. Four configurations are compared, in increasing number of layers fine-tuned:

- *Head only:* only the classification head is trained.
- *Head and 1 last layer:* the head and the last transformer layer (6th layer) are trained.
- *Head and 2 last layers:* the head and the last two transformer layers (6th and 5th layer) are trained.
- *Full network:* all parameters, including the embeddings, are trained.

Each configuration is trained for 3 epochs with a batch size of 32. A learning rate of $5 dot 10^(-5)$ is used for the configurations with unfrozen pre-trained layers, as recommended for fine-tuning BERT models. For the head-only configuration, a higher learning rate of $5 dot 10^(-3)$ is used, as the head is initialized randomly. The random seed is fixed, so that all configurations start with the same initialization of the head.

The results of all configurations are summarized in @tab:pretrained_results, together with the baseline logistic regression model.

#figure(
  table(
    columns: (3fr, 2fr, 2fr, 2fr),
    align: (left, right, right, right),
    [*Model*], [*Trained Weights*], [*Test Accuracy*], [*Macro $F_1$ score*],
    [Head only], [649 805], [57.47 %], [0.5627],
    [Head and 1 last layer], [7 737 677], [86.36 %], [0.8626],
    [Head and 2 last layers], [14 825 549], [90.19 %], [0.9016],
    [Full network], [67 012 685], [90.62 %], [0.9064],
    [_Baseline logistic regression_], [---], [_86.49 %_], [_0.8649_],
  ),
  caption: [Comparison of the fine-tuned configurations of DistilBERT on the Banking77 dataset.],
) <tab:pretrained_results>

With the pre-trained layers frozen and training only the head, the model reaches an accuracy of only 57.47 %, which is worse than all of the classifiers presented before. The most important layers to fine-tune are the last layers. Unfreezing the last layer increases the accuracy by almost 29 percentage points, reaching the level of the logistic regression. Unfreezing also the fifth layer (that is the second last) adds another 4 percentage points. Fine-tuning the full network does not improve the results of the model notably, as the accuracy is increased by only 0.43 percentage points, compared to the last two layers. Training only 22 % of the weights achieves almost the same accuracy as fine-tuning the full network.

The pre-trained model, with the last two layers being unfrozen, outperforms both previous models, i.e., logistic regression and transformer classifier. That is mainly due to the fact that the pre-trained model does not have to learn the language from the 8 002 queries alone, as it already has general knowledge of the language and only needs to adapt it to the task.

The Pareto frontier of the number of trained weights and the test accuracy is shown in @fig:pareto_frontier. Since the accuracy increases monotonically with the number of trained weights, all four configurations lie on the frontier.

#figure(
  image("figs/pareto_frontier.svg"),
  caption: [Pareto frontier of the fine-tuned configurations of DistilBERT on the Banking77 dataset.],
) <fig:pareto_frontier>

= Summary

*Workflow:* The workflow when working with text consists of splitting the data into train, validation and test subsets, cleaning and tokenizing the text, building the vocabulary from the train subset only, converting the tokens into a numerical representation (bag-of-words matrix or padded sequences of token IDs), training the model and evaluating it on the test subset.

*Computationally slow parts:* The slowest parts are the preprocessing of the text in pure Python (tokenization of 50 000 IMDb reviews), the self-attention of the transformer, whose cost grows quadratically with `max_len`, and the fine-tuning of the full pre-trained model with 66 million parameters. A dense bag-of-words matrix would not even fit into memory, so a sparse matrix has to be used.

*Properties of the data:* The model performance is mostly affected by the amount of data per class (only about 130 queries per class in Banking77, which is too few for a transformer trained from scratch), by the presence of strong keywords (which favour the bag-of-words model) and by the length of the texts (long IMDb reviews have to be truncated, while short Banking77 queries provide little word order to learn from).

*Something else:* The simple logistic regression outperformed the transformer trained from scratch on both datasets, while the pre-trained model outperformed both of them. Since the accuracy of the transformer was monitored on the test subset after each epoch, its results may be slightly optimistic and the validation subset should have been used instead.
