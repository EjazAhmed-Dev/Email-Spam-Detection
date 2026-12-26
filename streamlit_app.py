"""Streamlit interface for the Enron email spam detector."""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

from email_spam_detector import (
    DATASET_PATH,
    IMAGES_DIRECTORY,
    clean_dataset,
    create_confusion_matrix_figure,
    download_nltk_resources,
    evaluate_model,
    load_or_train_model,
    load_raw_dataset,
    predict_email,
    preprocess_email,
    prepare_data,
)


st.set_page_config(
    page_title="Email Spam Detector",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f7f9fc 0%, #edf3fa 100%);
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e3eaf3;
        padding: 16px;
        border-radius: 12px;
    }
    div.stButton > button[kind="primary"] {
        background: #2457a7;
        border: 0;
        border-radius: 9px;
        min-height: 44px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_application_assets():
    """Load data and reuse saved model files, training only when needed."""
    download_nltk_resources()
    raw_data = load_raw_dataset()
    labeled_data = clean_dataset(raw_data)
    prepared_data = prepare_data(labeled_data, show_example=False)
    model, vectorizer = load_or_train_model(prepared_data)
    evaluation = evaluate_model(prepared_data, model, vectorizer)

    IMAGES_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure = create_confusion_matrix_figure(evaluation["confusion_matrix"])
    figure.savefig(
        IMAGES_DIRECTORY / "confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)
    return raw_data, prepared_data, model, vectorizer, evaluation


@st.cache_data(show_spinner=False)
def read_dataset_bytes():
    """Read the exact downloaded CSV bytes for the dataset download button."""
    return DATASET_PATH.read_bytes()


try:
    with st.spinner(
        "Preparing the Enron dataset and loading the spam detector..."
    ):
        raw_dataset, prepared_data, model, vectorizer, evaluation = (
            load_application_assets()
        )
except requests.RequestException as error:
    st.error(
        "The dataset could not be downloaded. Check your internet connection "
        f"and refresh the app. Details: {error}"
    )
    st.stop()
except (LookupError, RuntimeError, ValueError) as error:
    st.error(f"The spam detector could not be initialized: {error}")
    st.stop()


st.sidebar.title("📧 Email Spam Detector")
st.sidebar.caption("NLP · TF-IDF · Multinomial Naive Bayes")
page = st.sidebar.radio(
    "Navigate",
    (
        "Home / Email Spam Detection",
        "Dataset Explorer",
        "Data Visualization",
        "Model Performance",
        "About Project",
    ),
)
st.sidebar.divider()
st.sidebar.caption(f"{len(prepared_data):,} usable labeled emails")


def show_home():
    st.title("Email Spam Detection")
    st.markdown(
        "Paste an email below and let the trained NLP model estimate whether "
        "it is **spam** or **ham**."
    )

    email_text = st.text_area(
        "Email message",
        height=230,
        placeholder=(
            "Paste the subject and body of an email here. "
            "The detector removes URLs and email addresses before analysis."
        ),
        key="email_input",
    )
    detect_clicked = st.button(
        "Detect Spam",
        type="primary",
        width="stretch",
    )

    if detect_clicked:
        if not email_text.strip():
            st.session_state["latest_prediction"] = None
            st.session_state["latest_email"] = email_text
            st.warning("Enter an email message before selecting Detect Spam.")
        else:
            result = predict_email(email_text, model, vectorizer)
            if result is None:
                st.session_state["latest_prediction"] = None
                st.session_state["latest_email"] = email_text
                st.warning(
                    "This message has no words left after preprocessing. "
                    "Enter an email containing readable words."
                )
            else:
                st.session_state["latest_prediction"] = result
                st.session_state["latest_email"] = email_text
                history = st.session_state.setdefault("prediction_history", [])
                history.insert(
                    0,
                    {
                        "Prediction": result["category"],
                        "Confidence": f"{result['confidence']:.2f}%",
                        "Message": " ".join(email_text.split())[:100],
                    },
                )
                del history[10:]

    result = st.session_state.get("latest_prediction")
    if result and st.session_state.get("latest_email") == email_text:
        if result["prediction"] == 1:
            st.error("⚠️ SPAM EMAIL")
        else:
            st.success("✅ NOT SPAM (HAM)")

        result_column, confidence_column = st.columns(2)
        result_column.metric("Predicted category", result["category"])
        confidence_column.metric(
            "Estimated model confidence",
            f"{result['confidence']:.2f}%",
        )
        st.progress(min(max(result["confidence"] / 100, 0.0), 1.0))
        st.caption(
            "Model confidence is an estimate, not a guarantee or security "
            "verdict."
        )
        with st.expander("See the text used by the model"):
            st.write(result["cleaned_text"] or "(No words remain.)")

    history = st.session_state.get("prediction_history", [])
    if history:
        st.subheader("Recent predictions")
        st.dataframe(
            pd.DataFrame(history),
            hide_index=True,
            width="stretch",
        )

    st.info(
        "Try a message such as: “Congratulations, you won a free prize. "
        "Click here to claim your reward.” Predictions always come from the "
        "trained model."
    )

    with st.expander("See an example of NLP preprocessing"):
        example_email = (
            "Congratulations! You won a FREE prize. "
            "Visit https://example.com to claim it."
        )
        st.markdown("**Original email:**")
        st.code(example_email)
        st.markdown("**After NLTK cleaning and preprocessing:**")
        st.code(preprocess_email(example_email) or "(No words remain.)")


def show_dataset_explorer():
    st.title("Dataset Explorer")
    st.write(
        "The table below is the original downloaded Enron-Spam CSV. The model "
        "uses cleaned subject and message text, while this page exposes the "
        "source columns."
    )

    total_emails = len(raw_dataset)
    source_labels = (
        raw_dataset["Spam/Ham"].astype("string").str.strip().str.lower()
    )
    spam_count = int(source_labels.eq("spam").sum())
    ham_count = int(source_labels.eq("ham").sum())
    total_column, spam_column, ham_column = st.columns(3)
    total_column.metric("Source email rows", f"{total_emails:,}")
    spam_column.metric("Labeled spam rows", f"{spam_count:,}")
    ham_column.metric("Labeled ham rows", f"{ham_count:,}")

    st.subheader("Dataset information")
    st.write(f"**Columns:** {', '.join(raw_dataset.columns.astype(str))}")
    missing_values = raw_dataset.isna().sum().rename("Missing values")
    st.dataframe(
        missing_values.to_frame(),
        width="stretch",
    )

    row_limit = st.slider(
        "Preview rows",
        min_value=5,
        max_value=100,
        value=10,
        step=5,
    )
    st.dataframe(
        raw_dataset.head(row_limit),
        hide_index=True,
        width="stretch",
    )

    st.download_button(
        "Download complete dataset CSV",
        data=read_dataset_bytes(),
        file_name="enron_spam_data.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption(
        f"The source CSV contains {total_emails:,} rows and "
        f"{len(raw_dataset.columns)} columns. The model's cleaned working "
        f"data contains {len(prepared_data):,} usable messages."
    )


def show_data_visualization():
    st.title("Data Visualization")
    st.write("Charts are generated from the downloaded, cleaned email dataset.")

    counts = prepared_data["label"].value_counts().reindex([0, 1], fill_value=0)
    class_names = ["Ham", "Spam"]
    class_counts = [int(counts.loc[0]), int(counts.loc[1])]
    chart_data = pd.DataFrame(
        {"Class": class_names, "Email count": class_counts}
    )

    pie_column, bar_column = st.columns(2)
    with pie_column:
        st.subheader("Spam vs. ham distribution")
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.pie(
            class_counts,
            labels=class_names,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#54a878", "#e76f51"],
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )
        axis.axis("equal")
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    with bar_column:
        st.subheader("Email count by class")
        figure, axis = plt.subplots(figsize=(6, 4))
        sns.barplot(
            data=chart_data,
            x="Class",
            y="Email count",
            hue="Class",
            palette={"Ham": "#54a878", "Spam": "#e76f51"},
            legend=False,
            ax=axis,
        )
        axis.set_xlabel("")
        axis.set_ylabel("Number of emails")
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    st.subheader("Email length distribution")
    word_lengths = prepared_data["text"].str.count(r"\S+")
    figure, axis = plt.subplots(figsize=(10, 4))
    sns.histplot(
        data=word_lengths.to_frame(name="words"),
        x="words",
        bins=40,
        color="#3973ac",
        ax=axis,
    )
    axis.set_xlabel("Words per email")
    axis.set_ylabel("Number of emails")
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)

    spam_column, ham_column = st.columns(2)
    for label, title, column, color in (
        (1, "Most frequent spam words", spam_column, "#e76f51"),
        (0, "Most frequent ham words", ham_column, "#54a878"),
    ):
        word_counts = Counter(
            " ".join(
                prepared_data.loc[
                    prepared_data["label"] == label, "clean_text"
                ].tolist()
            ).split()
        )
        common_words = word_counts.most_common(15)
        words_frame = pd.DataFrame(common_words, columns=["Word", "Count"])
        with column:
            st.subheader(title)
            figure, axis = plt.subplots(figsize=(7, 5))
            axis.barh(
                words_frame["Word"].iloc[::-1],
                words_frame["Count"].iloc[::-1],
                color=color,
            )
            axis.set_xlabel("Frequency")
            st.pyplot(figure, clear_figure=True)
            plt.close(figure)

    st.subheader("Dataset summary statistics")
    summary = pd.DataFrame(
        {
            "Statistic": [
                "Usable emails",
                "Ham emails",
                "Spam emails",
                "Average words per email",
                "Median words per email",
                "Longest email (words)",
            ],
            "Value": [
                f"{len(prepared_data):,}",
                f"{class_counts[0]:,}",
                f"{class_counts[1]:,}",
                f"{np.mean(word_lengths.to_numpy()):.1f}",
                f"{word_lengths.median():.0f}",
                f"{word_lengths.max():,}",
            ],
        }
    )
    st.dataframe(summary, hide_index=True, width="stretch")


def show_model_performance():
    st.title("Model Performance")
    st.write(
        "Metrics are calculated from predictions on the held-out 20% test "
        "split. The model and vectorizer are saved locally and reused."
    )

    metric_columns = st.columns(4)
    for column, title, key in zip(
        metric_columns,
        ("Accuracy", "Spam precision", "Spam recall", "Spam F1-score"),
        ("accuracy", "precision", "recall", "f1"),
    ):
        column.metric(title, f"{evaluation[key]:.2%}")

    report_rows = {
        name: values
        for name, values in evaluation["report"].items()
        if isinstance(values, dict)
    }
    report_frame = pd.DataFrame.from_dict(report_rows, orient="index")
    st.subheader("Classification report")
    st.dataframe(report_frame, width="stretch")

    st.subheader("Confusion matrix")
    figure = create_confusion_matrix_figure(evaluation["confusion_matrix"])
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)
    st.caption("Rows are actual classes; columns are predicted classes.")

    with st.expander("What do these metrics mean?"):
        st.markdown(
            """
            - **Accuracy:** share of all test emails classified correctly.
            - **Precision:** of emails predicted as spam, the share that
              actually are spam.
            - **Recall:** of actual spam emails, the share detected as spam.
            - **F1-score:** a combined measure of spam precision and recall.
            - **Confusion matrix:** shows correct classifications and the
              ham/spam mistakes separately.
            """
        )


def show_about_project():
    st.title("About the Project")
    st.markdown(
        """
        **Email Spam Detection Using NLP and Python** is a beginner-friendly
        university project for **Ma'am Mahnoor** (assignment date:
        **29-Nov-2026**).

        The application combines an email's subject and body, cleans the text
        with NLTK, converts it to TF-IDF features, and uses a
        **Multinomial Naive Bayes** classifier to estimate spam or ham.
        """
    )
    st.subheader("Technology")
    st.write(
        "Python · Streamlit · FastAPI · Pandas · NumPy · NLTK · "
        "Scikit-learn · "
        "Matplotlib · Seaborn · Joblib · Requests"
    )
    st.subheader("Project files")
    st.code(
        "app.py (Vercel web UI and API)\n"
        "streamlit_app.py\n"
        "email_spam_detector.py\n"
        "requirements.txt (Vercel API)\n"
        "requirements-streamlit.txt\n"
        "vercel.json\n"
        "enron_spam_data.csv\n"
        "models/spam_model.pkl\n"
        "models/tfidf_vectorizer.pkl\n"
        "images/confusion_matrix.png"
    )
    st.warning(
        "This educational model can make mistakes and should not be used as "
        "the only protection against suspicious or fraudulent email."
    )


if page == "Home / Email Spam Detection":
    show_home()
elif page == "Dataset Explorer":
    show_dataset_explorer()
elif page == "Data Visualization":
    show_data_visualization()
elif page == "Model Performance":
    show_model_performance()
else:
    show_about_project()
