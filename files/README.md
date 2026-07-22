# Auto Email / Ticket Categorizer

AI/ML Intern Assessment — Fobes Skill Itech

## What this is

A lightweight NLP classifier that reads an incoming support ticket (subject + body text)
and routes it to one of four departments: **Billing, Technical, HR, General**.

## Approach

1. **Dataset**: 140 hand-written, realistic support tickets (30 Billing, 30 Technical,
   40 HR, 40 General), stored in `tickets_dataset.csv`.
2. **Preprocessing**: lowercase, strip punctuation/numbers, remove stopwords.
3. **Feature representation**: TF-IDF over unigrams (`sklearn.TfidfVectorizer`).
4. **Model**: Multinomial Naive Bayes (`alpha=0.3`), a strong, fast baseline for
   short-text classification with limited data.
5. **Evaluation**: 80/20 stratified train/test split. Reports accuracy, per-class
   precision/recall/F1, and a confusion matrix.
6. **Live prediction**: the trained pipeline classifies new, unseen tickets on demand.

## Bonus objectives implemented

- **Confidence score**: every prediction returns the model's probability for the
  winning class, not just the label.
- **"Needs human review" threshold**: if the top confidence is below **60%**, the
  ticket is routed to `NEEDS HUMAN REVIEW` instead of being auto-assigned — this is
  the edge-case fallback for ambiguous tickets (see the "student discount" and
  "thank you" examples in the demo output, which correctly get flagged instead of
  being force-assigned to the wrong bucket).
- **Priority tagging**: a simple keyword rule (`down`, `urgent`, `not working`,
  `crash`, `error`, `asap`, etc.) flags a ticket as `urgent` or `normal` alongside
  the category.
- **CLI live demo**: run `python ticket_categorizer.py --demo` to type a ticket and
  get an instant category + confidence + priority.

## Results

- Test accuracy: **~86%** on the held-out split (varies slightly by random seed since
  the dataset is small).
- HR and Billing are the most cleanly separated classes (distinct vocabulary: "leave",
  "payslip" vs "invoice", "refund", "charged").
- General vs HR is the most common confusion, since general company questions
  ("policy", "process") can overlap in phrasing with HR questions.

## How to run

```bash
pip install pandas scikit-learn
python ticket_categorizer.py            # trains, evaluates, predicts sample tickets
python ticket_categorizer.py --demo     # also opens an interactive CLI
```

Or open `ticket_categorizer.ipynb` in Google Colab and run all cells.

## Reflection (what I'd improve with more data/time)

With more time I'd collect a larger, more varied dataset (ideally real anonymized
tickets) to reduce the General/HR overlap, and I'd add a proper validation set instead
of relying on one small held-out split. I'd also try a Logistic Regression or
Linear SVM baseline alongside Naive Bayes since they often edge it out on TF-IDF
features once the dataset grows past a few hundred examples, and add simple
data augmentation (synonym swaps) for the smaller classes. Finally, I'd log
low-confidence predictions that get routed to human review so the model can be
retrained on the corrections over time — that feedback loop is what would actually
make this production-ready.
