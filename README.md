A lightweight NLP classifier that routes support tickets to the correct department (Billing, Technical, HR, General) using TF-IDF and Multinomial Naive Bayes.

Beyond basic classification, the model is designed to be uncertainty-aware: every prediction includes a confidence score, and tickets falling below a 60% confidence threshold are routed to manual review rather than auto-assigned. Urgency tagging is handled as a separate, independent signal from category classification, reflecting how ticket triage works in practice.

Key features

TF-IDF vectorization + Multinomial Naive Bayes classification
Confidence scoring on every prediction
Automatic fallback to human review below a configurable confidence threshold
Keyword-based urgency tagging (urgent / normal)
CLI demo for real-time classification
~86% accuracy on a held-out test set (140-ticket labeled dataset)

Usage

bash
pip install pandas scikit-learn
python ticket_categorizer.py          
python ticket_categorizer.py --demo   
