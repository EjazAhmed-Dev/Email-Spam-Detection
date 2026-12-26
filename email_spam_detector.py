"""
Email Spam Detection Using NLP and Python

Downloads the Enron-Spam dataset, preprocesses email text, trains a
Multinomial Naive Bayes model, evaluates it, and accepts email predictions.
"""

import io
import re
import zipfile
from pathlib import Path

import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize


DATASET_URL = (
    "https://github.com/MWiechmann/enron_spam_data/"
    "raw/master/enron_spam_data.zip"
)
DATASET_PATH = Path(__file__).resolve().parent / "enron_spam_data.csv"
MODEL_DIRECTORY = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIRECTORY / "spam_model.pkl"
VECTORIZER_PATH = MODEL_DIRECTORY / "tfidf_vectorizer.pkl"
IMAGES_DIRECTORY = Path(__file__).resolve().parent / "images"
RANDOM_STATE = 42

STOP_WORDS = set()
STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()


def download_nltk_resources():
    """Download missing tokenization, stopword, and WordNet resources."""
    resources = (
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab/english"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    )
    for package, resource_path in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.data.find(resource_path + ".zip")
            except LookupError:
                if not nltk.download(package, quiet=True):
                    raise RuntimeError(
                        f"Could not download the NLTK resource '{package}'. "
                        "Check your internet connection and try again."
                    )

    try:
        global STOP_WORDS
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError as error:
        raise RuntimeError(
            "The NLTK English stopwords could not be loaded."
        ) from error


def _read_dataset_csv(csv_file):
    """Read an Enron-Spam CSV and check its required source columns."""
    import pandas as pd

    data = pd.read_csv(csv_file, encoding="ISO-8859-1")
    required_columns = {"Subject", "Message", "Spam/Ham"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"The dataset is missing required columns: {names}")
    return data


def load_raw_dataset():
    """Load the original CSV or download and save it when it is missing."""
    import requests

    if DATASET_PATH.exists():
        return _read_dataset_csv(DATASET_PATH)

    print("Downloading the Enron-Spam dataset...")
    response = requests.get(DATASET_URL, timeout=(15, 120))
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]
        if not csv_files:
            raise ValueError("The downloaded ZIP file contains no CSV file.")

        csv_name = next(
            (
                name for name in csv_files
                if "enron_spam_data" in name.lower()
            ),
            csv_files[0],
        )
        with archive.open(csv_name) as csv_file:
            raw_data = _read_dataset_csv(csv_file)

    raw_data.to_csv(DATASET_PATH, index=False)
    print(f"Saved a local CSV copy to: {DATASET_PATH.name}")
    return raw_data


def clean_dataset(raw_data):
    """Combine email fields and remove unusable labels, text, and duplicates."""
    import pandas as pd

    raw_count = len(raw_data)
    subject = raw_data["Subject"].fillna("").astype(str)
    message = raw_data["Message"].fillna("").astype(str)
    email_text = (subject + " " + message).str.strip()

    labels = (
        raw_data["Spam/Ham"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({"spam": 1, "ham": 0})
    )

    data = pd.DataFrame({"text": email_text, "label": labels})
    data = data.dropna(subset=["label"])
    data = data[data["text"].str.strip() != ""].copy()
    data["label"] = data["label"].astype(int)
    data = data.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    if data["label"].nunique() != 2:
        raise ValueError("The dataset must contain both spam and ham emails.")

    data.attrs["raw_count"] = raw_count
    return data


def load_dataset():
    """Load the original CSV and return its cleaned text and labels."""
    data = clean_dataset(load_raw_dataset())
    print("\nDataset loaded successfully.")
    print(f"Usable emails: {len(data):,}")
    print(
        "Rows excluded (invalid label, empty text, or duplicate): "
        f"{data.attrs['raw_count'] - len(data):,}"
    )
    print("Class counts:")
    class_counts = data["label"].map({0: "Ham", 1: "Spam"}).value_counts()
    print(class_counts.to_string())
    return data


def _preprocessing_steps(email):
    """Return each text-cleaning stage for display and model preparation."""
    text = str(email).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(
        r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", " ", text
    )
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = word_tokenize(text)
    without_stopwords = [
        token for token in tokens
        if token not in STOP_WORDS and len(token) > 1
    ]
    lemmatized = [
        LEMMATIZER.lemmatize(token) for token in without_stopwords
    ]
    stemmed = [STEMMER.stem(token) for token in lemmatized]

    return {
        "tokens": tokens,
        "without_stopwords": without_stopwords,
        "lemmatized": lemmatized,
        "stemmed": stemmed,
    }


def preprocess_email(email):
    """Clean an email and return its final, stemmed text for the model."""
    steps = _preprocessing_steps(email)
    return " ".join(steps["stemmed"])


def prepare_data(data, show_example=True):
    """Preprocess all messages and remove those with no usable words."""
    prepared_data = data.copy()
    prepared_data["clean_text"] = prepared_data["text"].apply(preprocess_email)
    prepared_data = prepared_data[
        prepared_data["clean_text"].str.strip() != ""
    ].copy()

    if prepared_data.empty or prepared_data["label"].nunique() != 2:
        raise ValueError(
            "Not enough usable messages from both classes remain after "
            "preprocessing."
        )

    if show_example:
        sample_email = prepared_data.iloc[0]["text"]
        steps = _preprocessing_steps(sample_email)
        print("\nPreprocessing example")
        print("Original email:")
        print(sample_email[:500])
        print("Tokenized words:")
        print(steps["tokens"][:40])
        print("After stopword removal:")
        print(steps["without_stopwords"][:40])
        print("After lemmatization:")
        print(steps["lemmatized"][:40])
        print("After stemming (final model text):")
        print(steps["stemmed"][:40])
        print(f"\nEmails ready for training: {len(prepared_data):,}")
    return prepared_data


def _split_data(data):
    """Create the repeatable, stratified 80/20 split used for training."""
    from sklearn.model_selection import train_test_split

    features = data["clean_text"]
    labels = data["label"]
    if labels.value_counts().min() < 2:
        raise ValueError(
            "At least two emails from each class are needed for a stratified "
            "train/test split."
        )

    return train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels,
    )


def train_model(data):
    """Fit TF-IDF on training data and train a Multinomial Naive Bayes model."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB

    train_text, _, train_labels, _ = _split_data(data)
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    train_features = vectorizer.fit_transform(train_text)

    model = MultinomialNB()
    model.fit(train_features, train_labels)
    return model, vectorizer


def load_or_train_model(data):
    """Reuse saved model files or train and save them when they are missing."""
    if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
        return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    model, vectorizer = train_model(data)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    return model, vectorizer


def evaluate_model(data, model, vectorizer):
    """Calculate actual held-out metrics from the fixed test split."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    _, test_text, _, test_labels = _split_data(data)
    test_features = vectorizer.transform(test_text)
    predictions = model.predict(test_features)

    report = classification_report(
        test_labels,
        predictions,
        labels=[0, 1],
        target_names=["Ham (Not Spam)", "Spam"],
        zero_division=0,
        output_dict=True,
    )
    return {
        "accuracy": accuracy_score(test_labels, predictions),
        "precision": precision_score(test_labels, predictions, zero_division=0),
        "recall": recall_score(test_labels, predictions, zero_division=0),
        "f1": f1_score(test_labels, predictions, zero_division=0),
        "report": report,
        "report_text": classification_report(
            test_labels,
            predictions,
            labels=[0, 1],
            target_names=["Ham (Not Spam)", "Spam"],
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            test_labels, predictions, labels=[0, 1]
        ),
    }


def create_confusion_matrix_figure(matrix):
    """Build a labeled Seaborn confusion matrix for Streamlit or Matplotlib."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axis = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"],
        ax=axis,
    )
    axis.set_title("Email Spam Detection - Confusion Matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    figure.tight_layout()
    return figure


def predict_email(email, model, vectorizer):
    """Return a model prediction and confidence for one email."""
    cleaned_email = preprocess_email(email)
    if not cleaned_email:
        return None

    email_features = vectorizer.transform([cleaned_email])
    prediction = int(model.predict(email_features)[0])
    probabilities = model.predict_proba(email_features)[0]
    predicted_class_index = list(model.classes_).index(prediction)
    confidence = probabilities[predicted_class_index] * 100

    return {
        "prediction": prediction,
        "category": "SPAM" if prediction == 1 else "NOT SPAM (HAM)",
        "confidence": float(confidence),
        "cleaned_text": cleaned_email,
    }


def main():
    """Run dataset preparation, model training, evaluation, and user testing."""
    import matplotlib.pyplot as plt
    import requests

    print("=" * 48)
    print("EMAIL SPAM DETECTION SYSTEM USING NLP AND PYTHON")
    print("=" * 48)

    try:
        download_nltk_resources()
        dataset = load_dataset()
        prepared_data = prepare_data(dataset)
        model, vectorizer = load_or_train_model(prepared_data)
        evaluation = evaluate_model(prepared_data, model, vectorizer)
    except requests.RequestException as error:
        raise RuntimeError(
            "Could not download the dataset. Check your internet connection "
            "and try again."
        ) from error
    except LookupError as error:
        raise RuntimeError(
            "An NLTK language resource is unavailable. Check your internet "
            "connection and try again."
        ) from error

    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy:  {evaluation['accuracy']:.4f}")
    print(f"Precision (spam): {evaluation['precision']:.4f}")
    print(f"Recall (spam):    {evaluation['recall']:.4f}")
    print(f"F1-score (spam):  {evaluation['f1']:.4f}")
    print("\nClassification report:")
    print(evaluation["report_text"])

    figure = create_confusion_matrix_figure(evaluation["confusion_matrix"])
    plt.show()
    plt.close(figure)

    print("\nTraining and evaluation are complete.")
    print("Enter an email message to classify it; type 'exit' to quit.")
    while True:
        email = input("\nEmail text: ")
        if email.strip().lower() == "exit":
            print("Thank you for using the Email Spam Detector.")
            break
        result = predict_email(email, model, vectorizer)
        if result is None:
            print("Please enter an email containing words.")
            continue
        print(f"\nPrediction: {result['category']}")
        print(f"Estimated model confidence: {result['confidence']:.2f}%")
        print("Confidence is an estimate, not a guarantee.")


if __name__ == "__main__":
    main()
