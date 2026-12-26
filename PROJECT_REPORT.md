# Interactive Email Spam Detection Using NLP, Python, and Streamlit

**Instructor:** Ma'am Mahnoor  
**Assignment date:** 29-Nov-2026  
**Language:** Python  
**Level:** Beginner / University Assignment

## 1. Introduction

Email is widely used for personal and professional communication, but inboxes
also receive unwanted and potentially deceptive messages. This project
demonstrates how Natural Language Processing (NLP) and a machine-learning
classifier can use the words in an email to predict whether it is spam or
ham (not spam).

## 2. Problem Statement

Manually sorting every incoming message is time-consuming. The project
implements a basic text classification system that learns from labeled
examples and predicts one of two classes for an email message: spam or ham.

## 3. Project Objectives

- Load a public dataset of real email messages with spam/ham labels.
- Clean and preprocess text using NLTK.
- Convert text to numerical features using TF-IDF.
- Train a Multinomial Naive Bayes classifier.
- Evaluate predictions on test data not used to fit the model.
- Save and reuse the trained classifier and TF-IDF vectorizer.
- Provide an interactive web interface to classify messages, inspect the
  dataset, view charts and evaluation metrics, and download the CSV.

## 4. Dataset Description

The program downloads the Enron-Spam dataset distributed by
[MWiechmann/enron_spam_data](https://github.com/MWiechmann/enron_spam_data).
The repository describes a combined CSV with `Subject`, `Message`,
`Spam/Ham`, and `Date` fields. `Spam/Ham` contains the text labels `spam` and
`ham`. The source repository reports 33,716 messages: 17,171 spam and 16,545
ham.

On first run, the project downloads the ZIP archive and saves the source CSV
locally as `enron_spam_data.csv`. It combines subject and body for the model.
Missing subjects or bodies become empty strings; invalid/missing labels and
empty combined messages are excluded; duplicate message/label pairs are
removed. The program displays the counts it actually loads. These source
counts are not a promise of the number retained after cleaning.

## 5. Tools and Technologies

- **Python:** application programming language.
- **NLTK:** tokenization, English stopwords, lemmatization, and stemming.
- **Pandas:** CSV loading, cleaning, and label handling.
- **NumPy:** available numerical dependency for the data-science stack; the
  implementation does not need direct NumPy calls.
- **Scikit-learn:** data splitting, TF-IDF, Naive Bayes, and metrics.
- **Matplotlib and Seaborn:** confusion matrix visualization.
- **Requests:** HTTP download of the dataset archive.
- **Streamlit:** interactive application and dashboard.
- **FastAPI:** Vercel-compatible email-classification API.
- **Joblib:** local persistence for the model and vectorizer.
- **Visual Studio Code:** editing and running the project.

Install dependencies from the project directory with:

```powershell
python -m pip install -r requirements-streamlit.txt
```

Launch the web application from the project directory with:

```powershell
streamlit run streamlit_app.py
```

## 6. NLP Preprocessing Techniques

The program applies these stages in order:

1. **Lowercasing:** makes words such as `Offer` and `offer` consistent.
2. **Removal:** removes URLs, email addresses, numbers, and punctuation.
3. **Tokenization:** splits text into word tokens using NLTK's
   `word_tokenize`.
4. **Stopword removal:** removes common English words such as `the` and
   `is`, which often carry little class-specific information.
5. **Lemmatization:** uses `WordNetLemmatizer` to reduce words toward a
   dictionary form.
6. **Stemming:** uses `PorterStemmer` to reduce words to simpler stems.

Lemmatization is performed before stemming. The script prints a real example
from the loaded dataset at each word-processing stage. The final stemmed text
is used by the vectorizer.

## 7. TF-IDF Feature Extraction

Machine-learning algorithms require numeric inputs. Term Frequency–Inverse
Document Frequency (TF-IDF) represents words and word pairs as weighted
numeric features. A term gets more weight when it is useful for a particular
message and less weight when it appears across many messages.

The program creates `TfidfVectorizer`, calls `fit_transform` on training text
only, and calls `transform` on test and user text. This prevents vocabulary
and inverse-document-frequency information from the test set leaking into
training.

## 8. Naive Bayes Classification Algorithm

Multinomial Naive Bayes estimates which category is more likely given the
observed word features. It combines evidence from the words with the
probability of each class in the training data. Its simplifying assumption
is that features are conditionally independent given a class. That
assumption is not fully true for natural language, but the algorithm is
simple, fast, and commonly used as a text-classification baseline.

## 9. System Workflow

1. Download NLTK resources and read or download the dataset.
2. Save the complete original CSV locally if it had to be downloaded.
3. Validate source columns, clean labels and email text, and report usable
   class counts.
4. Preprocess text by lowercasing, removing URLs and punctuation, tokenizing,
   removing stopwords, lemmatizing, and stemming.
5. Split examples into 80% training and 20% testing with `random_state=42`
   and stratification.
6. Fit TF-IDF on training text and transform test text.
7. Train Multinomial Naive Bayes and save the model and vectorizer with
   Joblib; reuse them on later application restarts.
8. Predict held-out test labels and calculate evaluation metrics.
9. Display a Streamlit dashboard with email prediction, dataset exploration,
   visualizations, and model performance.
10. Offer the original CSV as a download from the Dataset Explorer page.

## 10. Implementation

The reusable NLP and model implementation is in
[email_spam_detector.py](email_spam_detector.py), and the interactive
Streamlit dashboard is in [streamlit_app.py](streamlit_app.py), and the
Vercel-compatible browser interface and API are in [app.py](app.py).
Important functions include:

- `download_nltk_resources()`: downloads required NLTK language data.
- `load_raw_dataset()`: reads the local CSV or downloads and saves the
  complete source dataset.
- `clean_dataset()`: prepares the labeled subject and message text for
  classification.
- `preprocess_email()`: creates the final processed text used for model
  features.
- `prepare_data()`: preprocesses the dataset and can display intermediate
  NLP stages for a sample.
- `train_model()`: creates the train/test split, fits TF-IDF only on training
  data, and trains the classifier.
- `load_or_train_model()`: reuses or saves the model and vectorizer files.
- `evaluate_model()`: calculates metrics from held-out predictions.
- `predict_email()`: preprocesses an email and returns the model prediction
  and estimated class probability.
- `streamlit_app.py`: provides five navigable sections, prediction controls,
  charts, performance metrics, and CSV download.

## 11. Data Visualization

The **Data Visualization** page uses the actual cleaned downloaded dataset to
show spam/ham proportions as a pie chart and counts as a bar chart. It also
plots the distribution of email word lengths and the most frequent
preprocessed words separately for spam and ham. A summary table reports
class counts and email-length statistics. The **Dataset Explorer** page
shows the original source columns, missing-value counts, a row preview, and
provides a download button for the complete CSV.

## 12. Model Evaluation

All metrics are calculated from test-set predictions:

- **Accuracy:** proportion of test messages predicted correctly.
- **Precision for spam:** proportion of predicted spam that is truly spam.
- **Recall for spam:** proportion of actual spam that is detected.
- **F1-score for spam:** harmonic mean of spam precision and recall.
- **Classification report:** precision, recall, F1-score, and support for
  each class.
- **Confusion matrix:** compares actual class rows against predicted class
  columns. It exposes false spam alarms and missed spam.

Precision and recall answer different questions. A high spam recall means
fewer spam messages are missed; high spam precision means fewer legitimate
messages are incorrectly labeled spam. Accuracy alone can be misleading if
the classes are imbalanced.

## 13. Results and Discussion

The application displays source and cleaned dataset counts, evaluation
metrics, and a confusion matrix calculated from actual test predictions.
Dataset charts use the downloaded data, not example or manually entered
counts. No evaluation numbers are included in this report because they
should be taken from an actual run of the application. Results depend on the
exact downloaded data, cleaning, library versions, and fixed train/test
split.

## 14. Limitations

- Enron email data is historical and may not reflect current spam patterns.
- The model uses word and word-pair weights rather than deep contextual
  language understanding.
- Training and testing on one fixed split does not prove future performance.
- The estimated probability may be poorly calibrated.
- The classifier can make mistakes; its output must not be treated as a
  guarantee or as the only email security measure.
- The project is for educational demonstration, not production filtering.

## 15. Conclusion

This project demonstrates a full basic NLP classification workflow:
preprocessing, TF-IDF feature extraction, supervised model training,
evaluation, visualization, and interactive prediction. The implementation
uses common Python libraries and prints actual results at runtime rather
than hardcoding them.

## 16. References

1. MWiechmann, *The Enron-Spam dataset preprocessed in a single, clean CSV
   file*, [GitHub repository](https://github.com/MWiechmann/enron_spam_data).
2. NLTK documentation, [https://www.nltk.org/](https://www.nltk.org/).
3. Scikit-learn documentation, [https://scikit-learn.org/](https://scikit-learn.org/).
4. Pandas documentation, [https://pandas.pydata.org/docs/](https://pandas.pydata.org/docs/).
5. Requests documentation, [https://requests.readthedocs.io/](https://requests.readthedocs.io/).
6. Streamlit documentation, [https://docs.streamlit.io/](https://docs.streamlit.io/).
7. Joblib documentation, [https://joblib.readthedocs.io/](https://joblib.readthedocs.io/).

## Viva Questions and Answers

### 1. What is NLP?

Natural Language Processing is a field of computing that works with human
language, including tasks such as tokenization, text classification, and
translation.

### 2. What is tokenization?

Tokenization divides text into smaller units, usually words or punctuation
tokens. This program uses NLTK to produce word tokens.

### 3. What are stopwords?

Stopwords are common words such as `the` and `is` that may contribute little
to a simple document classifier. Removing them reduces some uninformative
features.

### 4. What is the difference between stemming and lemmatization?

Stemming cuts words down using simple rules and can produce a non-dictionary
stem. Lemmatization uses vocabulary and linguistic information to find a
dictionary form. This program demonstrates both, lemmatizing before
stemming.

### 5. What does TF-IDF do?

TF-IDF represents terms numerically, giving relatively more weight to terms
that are useful for a message and less to terms that occur in many messages.

### 6. Why is the vectorizer fitted only on training data?

Fitting on all data would let information from the test set influence the
features used during training. Fitting on training text only keeps the test
set held out for evaluation.

### 7. How does Naive Bayes work in this project?

It estimates the probability of spam and ham from training examples and
combines evidence from the email's TF-IDF word features to choose a class.

### 8. What is a false positive?

A false positive for spam is a legitimate ham message predicted as spam.

### 9. What is a false negative?

A false negative for spam is an actual spam message predicted as ham.

### 10. What is precision?

Spam precision is the fraction of messages predicted as spam that truly are
spam.

### 11. What is recall?

Spam recall is the fraction of all actual spam messages that the classifier
successfully detects.

### 12. What does the F1-score represent?

It is the harmonic mean of precision and recall, combining both into one
measure.

### 13. Why use an 80/20 split?

It reserves most examples for learning while holding back a test portion to
estimate performance on messages the model did not train on.

### 14. What does `random_state=42` do?

It makes the split repeatable for the same dataset and software behavior,
which helps compare runs.

### 15. Is the displayed confidence a guarantee?

No. It is the model's estimated probability for its selected class and can
be wrong or poorly calibrated.
