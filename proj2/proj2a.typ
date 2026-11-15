// [ADAML] Advanced Data Analysis and Machine Learning
//         Project 2a
//
// Lappeenranta-Lahti University of Technology
// School of Engineering Science
//
// Name: proj2a.typ
// Aut.: Moriom Akter
//       Matej Nedela
//       Monowarul Sabbir
// Date: 15/11/2026
// Ver.: 1.0

#set text(size: 9.5pt)
#set page(margin: 1.25cm)

#set document(
  title: "Advanced Data Analysis and Machine Learning (Project 2a)",
  author: ("Moriom Akter", "Matěj Neděla", "Monowarul Sabbir"),
  date: datetime(year: 2026, month: 11, day: 15),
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
  caption: [Data pipeline architecture.]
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
