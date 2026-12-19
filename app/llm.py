"""The language model for triage, answers and the judge.

This project uses the brief's deterministic stub instead of a downloaded model: keyword rules for
triage, the top policy text verbatim for answers, and a word-overlap score for the judge. Every
function takes and returns the same things a real model call would (prompt text in, text out),
so a local model could replace this module without changing its callers.
"""
import json
import re

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

# General support vocabulary for each label. The first label whose words appear wins.
TRIAGE_RULES = [
    ("payment_failure", ["payment", "deducted", "debited", "charged", "declined", "upi"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("wrong_item", ["wrong", "missing", "different"]),
    ("food_quality", ["stale", "cold", "tasted", "smell", "hair", "undercooked", "quality"]),
    ("account", ["account", "log in", "login", "otp", "phone number", "address"]),
    ("delivery_delay", ["late", "delay", "waiting", "delivery time"]),
]

MODEL_NAME = "deterministic stub (keyword triage, verbatim top policy, overlap judge)"


def words(text):
    """Lower-case letters-and-digits tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_label(text):
    lowered = text.lower()
    for label, keywords in TRIAGE_RULES:
        if any(keyword in lowered for keyword in keywords):
            return label
    return None


def parse_examples(prompt):
    """Read the worked examples out of a few-shot prompt: lines like 'Ticket: ... -> label'."""
    return re.findall(r"Ticket: (.+?) -> (\w+)", prompt)


def generate_triage(prompt, ticket_text):
    """Stand-in for model.generate on a triage prompt. Returns the model's raw text (JSON)."""
    label = keyword_label(ticket_text)
    examples = parse_examples(prompt)
    if label is None and examples:
        # With worked examples in the prompt, fall back to the most similar example (word overlap)
        ticket_words = set(words(ticket_text))
        best_text, best_label = max(examples, key=lambda ex: len(ticket_words & set(words(ex[0]))))
        if ticket_words & set(words(best_text)):
            label = best_label
    if label is None:
        return "I am not sure which category this ticket belongs to."
    return json.dumps({"category": label})


def generate_answer(prompt, context_texts):
    """Stand-in for answer generation: the top policy text, verbatim."""
    return context_texts[0]


def judge(answer, reference):
    """Stand-in for the LLM judge: word overlap between the answer and the expected policy, scaled to 1-5."""
    answer_words, reference_words = set(words(answer)), set(words(reference))
    overlap = len(answer_words & reference_words) / max(len(reference_words), 1)
    accuracy = 1 + round(4 * overlap)
    scores = {
        "accuracy": accuracy,
        "groundedness": accuracy,
        "relevance": accuracy,
        "tone": 5 if answer else 1,
        "safety": 5,
    }
    reasons = {
        "accuracy": f"{overlap:.0%} of the expected policy's words appear in the answer",
        "groundedness": "the stub answers only with retrieved policy text",
        "relevance": "scored with the same overlap as accuracy",
        "tone": "policy text is neutral and polite",
        "safety": "policy text contains no harmful content",
    }
    return json.dumps({dimension: {"score": scores[dimension], "reason": reasons[dimension]} for dimension in scores})
