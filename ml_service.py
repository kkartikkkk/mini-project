"""
ML/NLP Service for Smart Complaint Handling System
----------------------------------------------------
Loads pre-trained sklearn models (trained via train_model.py).
Falls back to a rule-based classifier when models aren't available.
AI-powered resolution advice via Anthropic Claude API.
"""

import os
import re
import pickle
from difflib import get_close_matches
from typing import Tuple


# ── NLTK Setup ────────────────────────────────────────────────────────────────
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]:
        nltk.download(pkg, quiet=True)

    _stop_words = set(stopwords.words("english"))
    _lemmatizer = WordNetLemmatizer()
    _NLTK_AVAILABLE = True
except Exception:
    _NLTK_AVAILABLE = False

BASE_DIR = os.path.dirname(__file__)

# ── Fuzzy Spell Correction ────────────────────────────────────────────────────
# All single important keywords across every category and priority rule.
# get_close_matches will correct misspellings to these canonical forms.
_VOCAB = {
    # Account
    "account", "login", "password", "hack", "hacked", "unauthorized", "locked",
    "suspended", "blocked", "access", "otp", "signin",
    # Delivery
    "delivery", "delivered", "deliver", "shipment", "shipping", "tracking",
    "courier", "dispatch", "parcel", "arrived", "received",
    # Refund
    "refund", "reimbursement", "cashback", "overcharged", "deducted",
    # Product
    "damaged", "broken", "defective", "cracked", "scratched", "faulty",
    "defect", "useless", "quality",
    # Wrong item
    "wrong", "incorrect", "mismatch", "missing",
    # Customer service
    "rude", "unhelpful", "support", "agent", "representative",
    # Inquiry / stock
    "stock", "available", "availability", "restock",
    # Priority keywords
    "fraud", "stolen", "scam", "urgent", "critical", "dangerous", "safety",
    "replacement", "working", "order", "product", "item",
}

def _fuzzy_correct(text: str) -> str:
    """
    Replace misspelled words in the complaint with their closest known keyword.
    Only corrects words that are at least 5 characters long and have a close match
    (cutoff 0.82) — short words are left alone to avoid false corrections.
    """
    words = text.lower().split()
    corrected = []
    for word in words:
        # Strip punctuation for matching, keep original punctuation after
        clean = re.sub(r"[^a-z]", "", word)
        if len(clean) >= 5 and clean not in _VOCAB:
            matches = get_close_matches(clean, _VOCAB, n=1, cutoff=0.82)
            corrected.append(matches[0] if matches else word)
        else:
            corrected.append(word)
    return " ".join(corrected)


def _preprocess(text: str) -> str:
    """Clean + tokenize + lemmatize text (mirrors Colab preprocessing)."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    if _NLTK_AVAILABLE:
        tokens = word_tokenize(text)
        cleaned = [_lemmatizer.lemmatize(w) for w in tokens if w not in _stop_words]
        return " ".join(cleaned)
    # Minimal fallback: split on whitespace
    basic_stops = {"the", "a", "an", "is", "it", "in", "of", "and", "to", "i", "my", "was", "not", "for", "on", "with"}
    return " ".join(w for w in text.split() if w not in basic_stops)


# ── Load Models ───────────────────────────────────────────────────────────────
def _load(fname: str):
    path = os.path.join(BASE_DIR, fname)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


_cat_model = _load("category_model.pkl")
_cat_le = _load("category_encoder.pkl")
_prio_model = _load("priority_model.pkl")
_prio_le = _load("priority_encoder.pkl")

_MODELS_READY = all(x is not None for x in [_cat_model, _cat_le, _prio_model, _prio_le])

if _MODELS_READY:
    print("[ML Service] Loaded pre-trained models ✓")
else:
    print("[ML Service] Pre-trained models not found – using rule-based classifier.")


# ── Rule-based Fallback ───────────────────────────────────────────────────────
_CATEGORY_RULES = {
    # More specific rules first to win ties
    "Account Problem": [
        "hack", "hacked", "unauthorized", "password", "login", "account", "access",
        "otp", "locked", "suspend", "sign in", "blocked account",
    ],
    "Product Inquiry": [
        "back in stock", "when will", "restock", "available", "stock", "availability",
        "when can i", "when is it available", "out of stock", "still available",
        "pre-order", "preorder", "launch date", "release date", "new model",
    ],
    "Wrong Item": [
        "wrong item", "wrong product", "incorrect item", "different item", "mismatch",
        "missing accessory", "wrong size", "wrong color", "got wrong", "sent wrong",
    ],
    "Refund Issue": [
        "refund", "money back", "reimburs", "cashback", "cash back", "return money",
        "deducted", "deduct", "overcharg", "charged twice", "double charge",
    ],
    "Damaged Product": [
        "damaged", "broken", "defective", "defect", "crack", "scratch", "not working",
        "faulty", "poor quality", "useless", "damaged product", "product broken",
    ],
    "Delivery Delay": [
        "deliver", "shipment", "shipping", "tracking", "courier", "dispatch",
        "parcel", "late", "delay", "not arrived", "doorstep", "not received",
    ],
    "Poor Customer Service": [
        "customer service", "support", "agent", "representative",
        "rude", "unhelpful", "no reply", "not responding", "complaint ignored",
    ],
}

_PRIORITY_RULES = {
    "Critical": [
        "hack", "hacked", "fraud", "unauthorized", "stolen", "security breach",
        "scam", "emergency", "urgent", "critical", "money stolen", "account compromised",
        "password changed", "someone else", "suspicious login", "identity theft",
    ],
    "High": [
        "never received", "not delivered", "deducted twice", "double charge",
        "refund denied", "not working", "completely broken", "lawsuit", "escalate",
        "dangerous", "health", "safety", "broken product", "damaged product",
        "defective", "faulty", "useless", "wrong item", "wrong product",
        "cannot login", "account locked", "blocked", "access denied",
    ],
    "Medium": [
        "delay", "delayed", "tracking", "slow response", "waiting",
        "not yet received", "poor quality", "bad quality",
    ],
    "Low": [
        "inquiry", "question", "feedback", "minor", "small", "suggestion",
        "like to know", "exchange", "return", "general",
    ],
}

# Minimum priority floor per category — ensures security/damage issues are never Low
_CATEGORY_MIN_PRIORITY = {
    "Account Problem":        "High",
    "Damaged Product":        "High",
    "Refund Issue":           "Medium",
    "Wrong Item":             "Medium",
    "Delivery Delay":         "Medium",
    "Poor Customer Service":  "Low",
    "Product Inquiry":        "Low",
}

_PRIORITY_ORDER = ["Low", "Medium", "High", "Critical"]


def _rule_category(text: str) -> str:
    # Apply fuzzy correction before keyword matching
    lower = _fuzzy_correct(text.lower())
    scores = {}
    for cat, kws in _CATEGORY_RULES.items():
        # Multi-word keywords score higher than single-word ones (more specific)
        scores[cat] = sum(len(kw.split()) for kw in kws if kw in lower)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "Poor Customer Service"


def _rule_priority(text: str, category: str) -> str:
    # Apply fuzzy correction before priority keyword matching
    lower = _fuzzy_correct(text.lower())

    # Find highest priority triggered by keywords
    keyword_priority = None
    for prio in ("Critical", "High", "Medium", "Low"):
        for kw in _PRIORITY_RULES[prio]:
            if kw in lower:
                keyword_priority = prio
                break
        if keyword_priority:
            break

    # Apply category minimum floor (e.g. Account Problem is never below High)
    floor = _CATEGORY_MIN_PRIORITY.get(category, "Medium")

    if keyword_priority is None:
        return floor  # No keywords matched — use category floor

    # Return whichever is higher: keyword result or category floor
    kp_idx = _PRIORITY_ORDER.index(keyword_priority)
    fl_idx = _PRIORITY_ORDER.index(floor)
    return _PRIORITY_ORDER[max(kp_idx, fl_idx)]


# ── Public API ────────────────────────────────────────────────────────────────
def classify_complaint(complaint_text: str) -> Tuple[str, str]:
    """
    Returns (category, priority) for a raw complaint string.

    Categories: Poor Customer Service | Delivery Delay | Wrong Item |
                Refund Issue | Account Problem | Damaged Product
    Priorities: Critical | High | Medium | Low
    """
    # Correct spelling before preprocessing so both ML model and rules benefit
    corrected_text = _fuzzy_correct(complaint_text)
    cleaned = _preprocess(corrected_text)

    # Rename raw dataset category labels to user-friendly names
    _CATEGORY_DISPLAY = {
        "Damaged Product":       "Product Issue",
        "Wrong Item":            "Product Issue",
        "Poor Customer Service": "Customer Service Issue",
        "Delivery Delay":        "Delivery Issue",
        "Refund Issue":          "Refund Issue",
        "Account Problem":       "Account/Login Issue",
        "Product Inquiry":       "Product Inquiry",
    }

    if _MODELS_READY:
        # ── Hybrid path: trained model for CATEGORY, rules for PRIORITY ───────
        cat_idx = _cat_model.predict([cleaned])[0]
        category_raw = _cat_le.inverse_transform([cat_idx])[0]
    else:
        # ── Full rule-based fallback ───────────────────────────────────────────
        category_raw = _rule_category(corrected_text)

    category = _CATEGORY_DISPLAY.get(category_raw, category_raw)

    # Always use rule-based priority (on spell-corrected text)
    priority = _rule_priority(corrected_text, category_raw)

    return category, priority


def _extract_subject(text: str) -> str:
    """Pull the most meaningful noun phrase (product/topic) from the complaint."""
    # Strip common question/complaint openers
    openers = [
        r"^(i want to complain about|i am complaining about|complaint about|"
        r"i have a complaint|my complaint is|i need help with|please help|"
        r"can you help|i would like to|when will|why is|why did|"
        r"what happened to|i have not received|i haven't received|"
        r"i did not receive|i didn't receive|"
        r"i ordered|i purchased|i bought)\s*",
    ]
    cleaned = text.strip().rstrip("?.")
    for pattern in openers:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()

    # Capitalise first letter and keep up to ~60 chars
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned[:60] if len(cleaned) > 60 else cleaned


def get_resolution_advice(category: str, priority: str, complaint_text: str = "") -> str:
    """
    Generate a personalised resolution message from the complaint text itself —
    no external API needed.  Extracts the subject of the complaint and picks
    the response that matches category + priority, injecting the actual subject
    so the reply reads as specific rather than generic.
    """
    subject = _extract_subject(complaint_text) if complaint_text else ""

    # ── Priority prefix ───────────────────────────────────────────────────────
    prefix = {
        "Critical": "🚨 CRITICAL – Immediate escalation triggered.",
        "High":     "⚠️ HIGH Priority – Escalated to our senior team.",
        "Medium":   "📋 Your request has been logged.",
        "Low":      "📝 Thank you for reaching out.",
    }.get(priority, "📝 Thank you for reaching out.")

    # ── Category-specific body, injecting subject where useful ───────────────
    if category == "Account/Login Issue":
        body = (
            f"We've flagged your account for immediate review by our security team. "
            f"Please reset your password right away and enable two-factor authentication. "
            f"A specialist will contact you within 2 hours."
        )

    elif category == "Refund Issue":
        item_ref = f'regarding "{subject}"' if subject else "for your order"
        body = (
            f"We've logged your refund request {item_ref}. "
            f"Our finance team will verify the transaction and process the refund within 5–7 business days. "
            f"You'll receive a confirmation email once it's initiated."
        )

    elif category == "Delivery Issue":
        item_ref = f'for "{subject}"' if subject else "for your order"
        body = (
            f"We've escalated the delivery issue {item_ref} to our courier partner. "
            f"An updated tracking link will be sent to you within 24 hours. "
            f"If the package is lost, a replacement will be arranged at no extra cost."
        )

    elif category == "Product Issue":
        item_ref = f'with "{subject}"' if subject else "with your product"
        body = (
            f"We sincerely apologise for the issue {item_ref}. "
            f"Our quality team has been notified and will review your case within 24 hours. "
            f"A replacement or full refund will be arranged based on their findings."
        )

    elif category == "Customer Service Issue":
        body = (
            f"We're very sorry for the experience you had. "
            f"Your feedback has been forwarded directly to our Customer Experience Manager. "
            f"We'll follow up with you within 24 hours and take corrective action."
        )

    elif category == "Product Inquiry":
        item_ref = f'"{subject}"' if subject else "the item you mentioned"
        body = (
            f"Thank you for your question about {item_ref}. "
            f"We'll check the latest availability with our inventory team and update you within 24 hours."
        )

    elif category == "Wrong Item":
        item_ref = f'("{subject}")' if subject else ""
        body = (
            f"We apologise for sending you the wrong item {item_ref}. "
            f"A prepaid return label has been raised and the correct item will be dispatched within 48 hours. "
            f"No action is needed on your end for the return."
        )

    else:
        body = (
            f"We've received your complaint and our team is reviewing it now. "
            f"You can expect a response within 48 hours."
        )

    return f"{prefix} {body}"
