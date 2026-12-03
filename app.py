
import streamlit as st
import pandas as pd
import pathlib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner machine learning app that "
    "automatically classifies support requests into three categories: "
    "Technology, Billing, and Account Access."
)

st.divider()


# -------------------------------
# Load Dataset
# -------------------------------

file_path = pathlib.Path(__file__).parent / "tickets.csv"

if not file_path.exists():
    st.error(
        "The tickets.csv file is missing. "
        "Place tickets.csv in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = file_path.read_text(encoding="utf-8")
    df = pd.read_csv(file_path)

except Exception:
    st.error(
        "The dataset could not be loaded. "
        "Please check your tickets.csv file."
    )
    st.stop()


# -------------------------------
# Validate Dataset
# -------------------------------

required_columns = ["request", "category"]

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

if not all(column in df.columns for column in required_columns):
    st.error(
        "Invalid dataset. The CSV must contain "
        "request and category columns."
    )
    st.stop()

if df[required_columns].isnull().any().any():
    st.error(
        "Invalid dataset. Missing values were found. "
        "Please fix the CSV file."
    )
    st.stop()

if (
    df["request"].astype(str).str.strip().eq("").any()
    or df["category"].astype(str).str.strip().eq("").any()
):
    st.error(
        "Invalid dataset. Blank requests or categories were found."
    )
    st.stop()

if len(df) != 90 or df["category"].value_counts().to_dict() != expected_counts:
    st.error(
        "Invalid dataset. It must contain exactly 90 requests: "
        "30 Technology, 30 Billing, and 30 Account Access."
    )
    st.stop()

if df["request"].duplicated().any():
    st.error(
        "Invalid dataset. Duplicate requests were found."
    )
    st.stop()


# -------------------------------
# Train and Evaluate Model
# -------------------------------

@st.cache_resource
def train_model(csv_data):

    data = pd.read_csv(
        pathlib.Path(__file__).parent / "tickets.csv"
    )

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# -------------------------------
# Dataset Information
# -------------------------------

st.header("Dataset Overview")

st.write("Your AI model was trained using 90 fictional support requests.")

counts = df["category"].value_counts()

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])

st.divider()


# -------------------------------
# Model Performance
# -------------------------------

st.header("Model Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Test Accuracy",
    f"{accuracy * 100:.1f}%"
)

col2.metric(
    "Test Examples",
    test_examples
)

st.write(
    "Accuracy measures how often the model correctly classified "
    "the fictional test examples. It does not measure confidence "
    "in an individual prediction."
)

st.caption(
    "The dataset was split into 80% training data and 20% testing data. "
    "The model only learns from the training data."
)

st.divider()


# -------------------------------
# Request Classification
# -------------------------------

st.header("Classify a Support Request")

st.write(
    "Enter a support request below. The AI will predict which "
    "department should handle it."
)

user_request = st.text_area(
    "Enter your support request:",
    height=150,
    placeholder="Example: My laptop keeps freezing when I open applications..."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not user_request.strip():
        st.warning(
            "Please enter a support request before clicking classify."
        )

    else:
        prediction = model.predict([user_request.strip()])[0]

        st.subheader("Predicted Category")

        st.success(prediction)

        st.write(
            f"This request was classified as **{prediction}**."
        )

st.divider()


# -------------------------------
# Example Requests
# -------------------------------

st.header("Example Requests")

st.write("Try entering one of these requests into the text box:")

st.markdown("""
1. **Technology:** My computer keeps freezing when I open applications.

2. **Billing:** I was charged twice for the same subscription.

3. **Account Access:** I forgot my password and cannot sign in.
""")

st.divider()


# -------------------------------
# How It Works
# -------------------------------

st.header("How It Works")

st.markdown("""
**1. Dataset:** The app loads 90 fictional support requests from tickets.csv.

**2. Training:** The dataset is divided into 80% training data and 20% testing data.

**3. TF-IDF:** Converts words into numerical information that the model can understand.

**4. Logistic Regression:** Learns patterns from the training examples to predict a category.

**5. Prediction:** The user enters a request, and the model predicts Technology, Billing, or Account Access.
""")

st.divider()


# -------------------------------
# Classroom Disclaimer
# -------------------------------

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)
