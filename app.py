import base64
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from math import isclose, isfinite
from pathlib import Path

import joblib
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODEL_PATH = ROOT / "models" / "emotion_model_lr.pkl"
VECTORIZER_PATH = ROOT / "models" / "tfidf_vectorizer.pkl"
MAX_CHARS = 5000
HISTORY_LIMIT = 50
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Emotion:
    name: str
    icon: str
    color: str
    tint: str


EMOTIONS = {
    0: Emotion("Neutral", "○", "#526886", "#EEF3FA"),
    1: Emotion("Anger", "ϟ", "#B63352", "#FFF0F3"),
    2: Emotion("Fear", "◇", "#7043B8", "#F5EEFF"),
    3: Emotion("Joy", "☺", "#147947", "#E0F8EB"),
    4: Emotion("Sadness", "☂", "#2865B6", "#EAF4FF"),
}


@dataclass(frozen=True)
class Prediction:
    text: str
    label: int
    timestamp: datetime
    probabilities: dict[int, float] | None

    @property
    def display_time(self) -> str:
        return self.timestamp.strftime("%d %b %Y · %H:%M:%S UTC")


@st.cache_resource(show_spinner=False)
def load_pipeline():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    if type(model) is not LogisticRegression or type(vectorizer) is not TfidfVectorizer:
        raise ValueError("Expected a LogisticRegression model and a TfidfVectorizer.")
    check_is_fitted(model)
    check_is_fitted(vectorizer)
    labels = tuple(model.classes_)
    if len(labels) != len(EMOTIONS) or set(labels) != set(EMOTIONS):
        raise ValueError("Model classes must match the expected labels 0–4.")
    width = len(vectorizer.get_feature_names_out())
    if width != model.n_features_in_ or width != model.coef_.shape[1]:
        raise ValueError(f"Feature mismatch: vectorizer has {width:,}, model expects {model.n_features_in_:,}.")
    return model, vectorizer


def classify(text: str, model: LogisticRegression, vectorizer: TfidfVectorizer) -> Prediction:
    transformed_text = vectorizer.transform([text])
    label = int(model.predict(transformed_text)[0])
    probabilities = None
    predict_proba = getattr(model, "predict_proba", None)
    if callable(predict_proba):
        try:
            scores = [float(score) for score in predict_proba(transformed_text)[0]]
            if (
                len(scores) != len(model.classes_)
                or any(not isfinite(score) or not 0 <= score <= 1 for score in scores)
                or not isclose(sum(scores), 1.0, abs_tol=1e-8)
            ):
                raise ValueError("Unexpected probability output.")
            probabilities = dict(zip(map(int, model.classes_), scores, strict=True))
        except Exception:
            LOGGER.exception("Saved model could not provide usable class probabilities.")
    return Prediction(text, label, datetime.now(timezone.utc), probabilities)


def card_marker():
    st.html('<span class="card-marker"></span>')


def render_sidebar():
    logo = base64.b64encode((ASSETS / "logo.png").read_bytes()).decode("ascii")
    st.sidebar.html(f'<div class="brand"><img alt="" src="data:image/png;base64,{logo}"><span>Emotion AI</span></div>')
    for name, icon in (("Analyze", "home"), ("History", "history"), ("About", "info")):
        st.sidebar.button(
            name,
            key=f"nav_{name}",
            icon=f":material/{icon}:",
            width="stretch",
            type="primary" if st.session_state.page == name else "secondary",
            on_click=st.session_state.update,
            args=({"page": name},),
        )


def hero(title, subtitle):
    st.html(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>')


def render_bars(probabilities):
    st.subheader("Emotion scores")
    for label, emotion in EMOTIONS.items():
        value = probabilities[label]
        st.html(f"""
            <div class="prob-row">
              <span>{emotion.name}</span>
              <div class="prob-track" aria-hidden="true">
                <div class="prob-fill" style="width:{value * 100}%;--color:{emotion.color}"></div>
              </div>
              <strong>{value:.1%}</strong>
            </div>
        """)


def render_donut(probabilities):
    top = max(probabilities, key=probabilities.__getitem__)
    with st.container(border=True, key="visualization"):
        st.subheader("Visualization")
        donut, legend = st.columns((1, 1), vertical_alignment="center")
        with donut:
            fig = go.Figure(go.Pie(
                labels=[emotion.name for emotion in EMOTIONS.values()],
                values=[probabilities[label] for label in EMOTIONS],
                marker={"colors": [emotion.color for emotion in EMOTIONS.values()], "line": {"color": "white", "width": 2}},
                hole=.68,
                sort=False,
                showlegend=False,
                textinfo="none",
                hovertemplate="%{label} %{percent:.1%}<extra></extra>",
            ))
            fig.update_layout(
                template="plotly_white", height=235, margin=dict(l=8, r=8, t=6, b=6),
                paper_bgcolor="rgba(0,0,0,0)",
                annotations=[dict(text=f"<b>{probabilities[top]:.1%}</b><br>{EMOTIONS[top].name}",
                                  x=.5, y=.5, showarrow=False, font=dict(size=16, color="#17213B"))],
            )
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        with legend:
            st.caption("Highest probability")
            st.markdown(f"**{EMOTIONS[top].name} · {probabilities[top]:.1%}**")
            for label, emotion in EMOTIONS.items():
                st.html(f'<div class="legend-row"><span style="background:{emotion.color}"></span>{emotion.name} ({probabilities[label]:.1%})</div>')
        st.caption("The scores are model probabilities for this text. Test accuracy is measured separately.")


def render_result_card(result):
    emotion = EMOTIONS[result.label]
    st.subheader("Result")
    st.html(f"""
        <div class="result" style="--color:{emotion.color};--tint:{emotion.tint}">
          <span class="result-icon" aria-hidden="true">{emotion.icon}</span>
          <div><div class="result-label">Predicted emotion</div><div class="result-name">{emotion.name}</div></div>
        </div>
    """)
    st.caption(f"Logistic Regression · {result.display_time}")
    with st.expander("View analyzed text"):
        st.html(f'<div class="user-text">{escape(result.text)}</div>')


def render_prediction(result):
    with st.container(border=True, key="prediction"):
        if result.probabilities is None:
            render_result_card(result)
            st.caption("Class probabilities are unavailable for this prediction.")
        else:
            result_column, scores_column = st.columns((1, 1.25))
            with result_column:
                render_result_card(result)
            with scores_column:
                render_bars(result.probabilities)
    if result.probabilities is not None:
        render_donut(result.probabilities)


def analyze():
    hero("Emotion Classification", "Understand the emotional tone behind your text using Artificial Intelligence.")
    with st.container(key="composer"):
        text = st.text_area("Text to analyze", height=170, max_chars=MAX_CHARS, key="draft_input",
                            placeholder="Paste a message, a review, or a few sentences…", label_visibility="collapsed")
        st.session_state.saved_draft = text
        st.html(f'<div class="resting-count">{len(text):,} / {MAX_CHARS:,} characters</div>')
        submitted = st.button("Analyze Emotion", icon=":material/auto_awesome:", type="primary", width="stretch")
    if submitted:
        if not text.strip():
            st.warning("Enter some text before analyzing.")
            return
        if len(text) > MAX_CHARS:
            st.warning(f"Keep the input to {MAX_CHARS:,} characters or fewer.")
            return
        missing = [path for path in (MODEL_PATH, VECTORIZER_PATH) if not path.is_file()]
        if missing:
            for path in missing:
                st.error(f"Required model file is missing: {path.relative_to(ROOT).as_posix()}")
            return
        try:
            with st.spinner("Loading the saved model and analyzing your text…"):
                model, vectorizer = load_pipeline()
                result = classify(text, model, vectorizer)
        except ValueError as error:
            LOGGER.exception("Model validation or inference failed.")
            st.error(f"Emotion analysis failed. {error}")
            return
        except Exception:
            LOGGER.exception("Could not load the saved pipeline or predict.")
            st.error("Emotion analysis failed. Check the model files, installed dependencies, and server logs.")
            return
        st.session_state.latest = result
        st.session_state.history = [result, *st.session_state.history][:HISTORY_LIMIT]
    if st.session_state.latest is not None:
        render_prediction(st.session_state.latest)


def history():
    hero("Prediction History", f"Review up to {HISTORY_LIMIT} predictions from this session.")
    if not st.session_state.history:
        st.info("Analyze some text to see it here.")
        return
    if st.button("Clear History", icon=":material/delete:"):
        st.session_state.history = []
        st.rerun()
    for result in st.session_state.history:
        emotion = EMOTIONS[result.label]
        with st.container(border=True):
            card_marker()
            st.html(f'<strong style="color:{emotion.color}"><span aria-hidden="true">{emotion.icon}</span> {emotion.name}</strong>')
            st.caption(result.display_time)
            st.html(f'<div class="user-text">{escape(result.text)}</div>')


def about():
    hero("About Emotion AI", "An NLP-based application that classifies text into five emotional categories.")
    with st.container(border=True):
        card_marker()
        st.subheader("How classification works")
        st.markdown("""
**Natural language processing (NLP)** uses computational methods to analyze human language.

**TF-IDF** represents text numerically. It combines how often a term appears in the input with how common that term was across the training corpus. This saved vectorizer uses word unigrams and bigrams, with 50,000 features.

**Logistic Regression** learns weights for text features. It combines those features into class scores and selects a predicted emotion. For this model, multiclass probabilities describe the relative support for each emotion.

**Prediction pipeline** · Input text → saved TF-IDF vectorizer → saved Logistic Regression model → emotion label and available class probabilities.
        """.strip())
    with st.container(border=True):
        card_marker()
        st.subheader("Model evaluation")
        st.metric("Reported experimental test accuracy", "69.37%")
        st.write("This result describes the project’s test evaluation. Performance on new text can vary with its subject, wording, and similarity to the evaluation data.")
        st.caption("Python · NLP · TF-IDF · Logistic Regression · scikit-learn · Joblib · Streamlit · Plotly")


def main():
    st.set_page_config(page_title="Emotion AI", page_icon=str(ASSETS / "logo.png"), layout="wide")
    st.html(str(ASSETS / "dashboard.css"))
    for key, default in {"page": "Analyze", "saved_draft": "", "history": [], "latest": None}.items():
        st.session_state.setdefault(key, default)
    if "draft_input" not in st.session_state:
        st.session_state.draft_input = st.session_state.saved_draft
    render_sidebar()
    {"Analyze": analyze, "History": history, "About": about}[st.session_state.page]()


if __name__ == "__main__":
    main()
