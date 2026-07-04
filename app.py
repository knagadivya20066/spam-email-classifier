"""
app.py
------
Streamlit web interface for the Spam Email / SMS Classifier.

Loads the already-trained model (models/spam_model.pkl) and TF-IDF
vectorizer (models/tfidf_vectorizer.pkl) — both produced by running
`train.py` — and lets a user paste in a message to see whether it's
classified as Spam or Not Spam, along with the model's confidence.

Run with:
    streamlit run app.py
"""

import os
import pickle

import streamlit as st

from preprocess import clean_text

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")


# ---------------------------------------------------------------------------
# Page configuration — set once, first, before any other Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Model loading (cached so the pickle files are only read once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """Load the trained model and TF-IDF vectorizer from disk."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        return None, None

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


def predict_message(message: str, model, vectorizer):
    """Clean, vectorize, and classify a single message. Returns (label, confidence)."""
    cleaned = clean_text(message)
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]
    confidence = probabilities[prediction]

    label = "Spam" if prediction == 1 else "Not Spam"
    return label, confidence


# ---------------------------------------------------------------------------
# Light custom styling — keeps Streamlit's defaults but tightens things up
# and gives the result card a bit of visual polish.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.5rem;
        max-width: 720px;
    }
    .subtitle {
        color: #6b7280;
        font-size: 1.02rem;
        margin-top: -0.6rem;
        margin-bottom: 1.6rem;
    }
    .result-card {
        padding: 1.4rem 1.6rem;
        border-radius: 12px;
        margin-top: 1.2rem;
        border: 1px solid rgba(0,0,0,0.06);
    }
    .result-spam {
        background: linear-gradient(135deg, #fef2f2, #fee2e2);
        border-color: #fca5a5;
    }
    .result-ham {
        background: linear-gradient(135deg, #f0fdf4, #dcfce7);
        border-color: #86efac;
    }
    .result-label {
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
    }
    .result-spam .result-label { color: #b91c1c; }
    .result-ham .result-label { color: #15803d; }
    .result-sub {
        color: #4b5563;
        font-size: 0.95rem;
    }
    div.stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.55rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("## 📧 Spam Email / SMS Classifier")
st.markdown(
    '<p class="subtitle">Paste in a message and check whether it looks like spam. '
    "Powered by TF-IDF vectorization + a Multinomial Naive Bayes classifier "
    "trained on the SMS Spam Collection Dataset.</p>",
    unsafe_allow_html=True,
)

model, vectorizer = load_artifacts()

if model is None or vectorizer is None:
    st.error(
        "⚠️ Trained model files not found in the `models/` folder. "
        "Please run `python train.py` first to train and save the model, "
        "then restart this app."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Input area
# ---------------------------------------------------------------------------
message = st.text_area(
    "Enter an email or SMS message",
    height=150,
    placeholder="e.g. Congratulations! You've WON a free prize, call now to claim your reward!!!",
)

col1, col2 = st.columns([1, 1])
with col1:
    predict_clicked = st.button("🔍 Predict", type="primary")
with col2:
    clear_clicked = st.button("🧹 Clear")

if clear_clicked:
    st.rerun()

# ---------------------------------------------------------------------------
# Prediction + result display
# ---------------------------------------------------------------------------
if predict_clicked:
    if not message.strip():
        st.warning("Please enter a message before predicting.")
    else:
        label, confidence = predict_message(message, model, vectorizer)

        if label == "Spam":
            st.markdown(
                f"""
                <div class="result-card result-spam">
                    <div class="result-label">🚫 Spam</div>
                    <div class="result-sub">Confidence: {confidence:.2%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card result-ham">
                    <div class="result-label">✅ Not Spam</div>
                    <div class="result-sub">Confidence: {confidence:.2%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.progress(float(confidence))

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Model: Multinomial Naive Bayes · Features: TF-IDF (max 3,000 features) · "
    "Dataset: SMS Spam Collection (5,169 messages)"
)
