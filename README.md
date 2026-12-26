# Interactive Email Spam Detector

A university NLP project that classifies an email message as **SPAM** or
**NOT SPAM (HAM)** using NLTK preprocessing, TF-IDF, and Multinomial Naive
Bayes. The Streamlit dashboard also explores the Enron-Spam dataset, displays
data visualizations and measured model performance, and offers the source CSV
for download.


## Email Spam Detection images

| Home / Email Spam Detection | Recent predictions |
|---|---|
| <img width="1917" height="867" alt="image" src="https://github.com/user-attachments/assets/976c7b30-d5e5-4a41-bf9d-1d308fce5f6d" /> | <img width="1444" height="711" alt="image" src="https://github.com/user-attachments/assets/30c38507-14ba-4249-867a-03874ce3ef45" /> |


## Project visuals

| Spam and ham distribution | Email length distribution |
|---|---|
| ![Spam and ham distribution](images/spam_ham_distribution.png) | ![Email length distribution](images/email_length_distribution.png) |

| Frequent words by class | Held-out model results |
|---|---|
| ![Most frequent spam and ham words](images/frequent_words.png) | ![Confusion matrix](images/confusion_matrix.png) |

## Project structure

```text
NLP_Email_Spam_Detector/
├── app.py
├── streamlit_app.py
├── email_spam_detector.py
├── enron_spam_data.csv
├── requirements.txt
├── requirements-streamlit.txt
├── vercel.json
├── README.md
├── PROJECT_REPORT.md
├── models/
│   ├── spam_model.pkl
│   └── tfidf_vectorizer.pkl
└── images/
    ├── confusion_matrix.png
    ├── email_length_distribution.png
    ├── frequent_words.png
    └── spam_ham_distribution.png
```

The dataset is included and is downloaded automatically if missing. The first
app startup trains the classifier and saves both model files; later restarts
reuse them. The confusion matrix is generated from held-out test predictions.

## Install and run in VS Code

Use Python 3.9 or newer. Open the project folder in VS Code, open **Terminal >
New Terminal**, and run these PowerShell commands. Calling the virtual
environment's Python directly avoids needing to activate it:

`requirements.txt` contains the smaller Vercel API dependency set.
`requirements-streamlit.txt` adds the dashboard's visualization and UI
dependencies for local use.

```powershell
cd "E:\Nlp project\NLP_Email_Spam_Detector"
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -m streamlit run .\streamlit_app.py
```

On the first launch, the app downloads the dataset and required NLTK
resources, preprocesses the data, trains the model, evaluates it, and saves
the model and vectorizer. This first preparation takes longer than subsequent
launches. Keep the Streamlit terminal open and use the local URL it prints
(usually `http://localhost:8501`).

## Vercel web app and API

Vercel serves a browser-based email checker at the deployment URL. The page
sends messages to the FastAPI endpoint in `app.py`. The interactive Streamlit
dashboard remains available locally with the command above. `GET /api/health`
checks the API, and `POST /api/predict` classifies an email:

```json
{"email": "Congratulations, you won a free prize. Click here to claim it."}
```

The response contains the predicted category, confidence estimate, and
preprocessed text. Interactive API documentation is available at `/docs`.
The deployed function loads the committed model files and downloads any
missing NLTK language resources when the first prediction is requested.
To run the API locally, use:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

## Using the application

Use the sidebar to switch among five sections:

1. **Home / Email Spam Detection:** paste an email and select **Detect Spam**.
   The result shows the model prediction, estimated confidence, and cleaned
   text used as input. Expand the preprocessing example to compare original
   and processed sample text. Enter another email to test again.
2. **Dataset Explorer:** view source columns, row counts, missing values, and
   a preview. Select **Download complete dataset CSV** to download the actual
   local source CSV.
3. **Data Visualization:** explore the ham/spam pie chart and bar chart,
   message-length histogram, most frequent spam and ham words, and summary
   statistics. Charts use the downloaded dataset after cleaning.
4. **Model Performance:** view accuracy, spam precision, spam recall, spam
   F1-score, the classification report, and confusion-matrix heatmap.
5. **About Project:** review the project purpose, technologies, and
   limitations.

The prediction is made by the trained classifier, not by hardcoded
keywords. If the message is empty or contains no words after preprocessing,
the app asks for readable email text instead of presenting a prediction.
Confidence is an estimate, not a guarantee.

## Dataset and preprocessing

The application downloads the Enron-Spam CSV archive from
[MWiechmann/enron_spam_data on GitHub](https://github.com/MWiechmann/enron_spam_data)
and saves `enron_spam_data.csv` beside the application. The source CSV
contains `Subject`, `Message`, `Spam/Ham`, and other source columns. The
dashboard downloads these original CSV bytes.

The source repository reports 33,716 labeled emails (17,171 spam and 16,545
ham). The application displays counts from the downloaded source and from
the cleaned messages actually used by the model. Missing subject/body values
are treated as empty text; invalid labels, empty messages, and duplicate
message/label pairs are excluded from model training.

NLP processing lowercases text; removes URLs, email addresses, numbers, and
punctuation; tokenizes with NLTK; removes stopwords; lemmatizes; and applies
Porter stemming. TF-IDF is fitted only on the 80% training split and then
used to transform the 20% test split and new emails. A fixed random state
makes the split reproducible.

## Results and limitations

All reported evaluation metrics are calculated from test predictions on the
actual dataset; no metric values are hardcoded. Accuracy is the share of
correct test predictions. Spam precision measures how many predicted spam
messages really are spam; spam recall measures how much of the actual spam
was detected. F1-score combines spam precision and recall. The confusion
matrix shows the actual-versus-predicted class counts.

Enron email is historical and may not reflect current spam. The model uses
word-based TF-IDF and can miss context, and its confidence can be
miscalibrated. Treat predictions as educational estimates, not as the only
email security measure.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the full assignment report and
viva questions.
