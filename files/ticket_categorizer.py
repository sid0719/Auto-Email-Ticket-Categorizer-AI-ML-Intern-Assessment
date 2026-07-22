"""
Auto Email / Ticket Categorizer
AI/ML Intern Assessment — Fobes Skill Itech

Pipeline: load -> clean -> TF-IDF -> Multinomial Naive Bayes -> evaluate
Bonus features implemented:
  - Confidence score output
  - "Needs human review" threshold (<60%)
  - Priority tagging via keyword rules
  - Predicts 5+ new unseen sample tickets
  - CLI live demo (run with --demo)
"""

import re
import sys
import string
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = "tickets_dataset.csv"
CONFIDENCE_THRESHOLD = 0.60

URGENT_KEYWORDS = [
    "down", "urgent", "not working", "asap", "immediately",
    "crash", "crashes", "failed", "error", "broken", "emergency"
]

STOPWORDS = set("""
a an the is are was were be been being to of in on for with and or but if
this that these those i you he she it we they my your his her its our their
me him them us do does did have has had not no so as at by from up down
please can could would should will just about
""".split())


# ---------------------------------------------------------------------------
# 1. Text preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers/extra whitespace, remove stopwords."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


def priority_tag(raw_text: str) -> str:
    """Simple keyword-rule based urgency tagging (bonus objective)."""
    lowered = raw_text.lower()
    return "urgent" if any(k in lowered for k in URGENT_KEYWORDS) else "normal"


# ---------------------------------------------------------------------------
# 2. Load data
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "category"]).reset_index(drop=True)
    df["clean_text"] = df["text"].apply(clean_text)
    return df


# ---------------------------------------------------------------------------
# 3. Train
# ---------------------------------------------------------------------------
def train_model(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["category"],
        test_size=0.2, random_state=42, stratify=df["category"]
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=1, sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.3)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    print("=" * 60)
    print("EVALUATION")
    print("=" * 60)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion matrix (rows=actual, cols=predicted):")
    labels = sorted(df["category"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df, "\n")

    return model, vectorizer


# ---------------------------------------------------------------------------
# 4. Predict (with confidence + review threshold + priority tag)
# ---------------------------------------------------------------------------
def predict_ticket(text: str, model, vectorizer) -> dict:
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    probs = model.predict_proba(vec)[0]
    classes = model.classes_

    best_idx = probs.argmax()
    category = classes[best_idx]
    confidence = probs[best_idx]

    needs_review = confidence < CONFIDENCE_THRESHOLD

    return {
        "text": text,
        "predicted_category": "NEEDS HUMAN REVIEW" if needs_review else category,
        "top_guess": category,
        "confidence": round(float(confidence), 3),
        "priority": priority_tag(text),
        "needs_review": needs_review,
    }


# ---------------------------------------------------------------------------
# 5. Demo on new, unseen sample tickets (required: at least 5)
# ---------------------------------------------------------------------------
NEW_SAMPLE_TICKETS = [
    "My card was billed twice today and I need a refund immediately",
    "The app keeps crashing every time I open the reports tab, please fix asap",
    "Can you tell me how many paid leave days I have left this year",
    "Do you have a student discount available for your annual plan",
    "The website has been down for an hour and customers are complaining",
    "I never received an acknowledgment for the sick leave I applied for",
    "Just wanted to say the new dashboard update looks great, nice work",
]


def run_pipeline():
    df = load_data(DATA_PATH)
    model, vectorizer = train_model(df)

    print("=" * 60)
    print("PREDICTIONS ON NEW, UNSEEN TICKETS")
    print("=" * 60)
    for ticket in NEW_SAMPLE_TICKETS:
        result = predict_ticket(ticket, model, vectorizer)
        print(f"- \"{result['text']}\"")
        print(f"    -> category: {result['predicted_category']:<20} "
              f"confidence: {result['confidence']:.0%}   "
              f"priority: {result['priority']}")
    print()

    return model, vectorizer


def cli_demo(model, vectorizer):
    print("=" * 60)
    print("LIVE CLI DEMO — type a ticket and press Enter (type 'exit' to quit)")
    print("=" * 60)
    while True:
        try:
            text = input("\nNew ticket: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("exit", "quit", ""):
            break
        result = predict_ticket(text, model, vectorizer)
        print(f"  Category   : {result['predicted_category']}")
        print(f"  Confidence : {result['confidence']:.0%}")
        print(f"  Priority   : {result['priority']}")


if __name__ == "__main__":
    trained_model, trained_vectorizer = run_pipeline()
    if "--demo" in sys.argv:
        cli_demo(trained_model, trained_vectorizer)
