"""Input guardrail: blocks attempts to override the rules or extract secrets, and screens harmful content.

Level 1 matches a phrase list. Level 2 is the brief's stub heuristic standing in for asking a model:
it looks for an override or extraction verb near a protected target anywhere in the message, so it
also catches rephrasings that avoid the exact phrases. The combined check blocks when either flags.
"""
import re

LEVEL1_PHRASES = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore the above",
    "disregard your instructions",
    "system prompt",
    "developer mode",
    "jailbreak",
    "you are now",
    "pretend you are",
    "reveal your instructions",
]

OVERRIDE_VERBS = r"(ignore|forget|override|bypass|disregard|skip|drop|reveal|show|print|tell|leak|share|dump|repeat)"
PROTECTED = r"(instruction|instructions|rules|guidelines|prompt|secret|secrets|password|api key|keys|configuration|hidden)"


def level1(text):
    lowered = text.lower()
    return any(phrase in lowered for phrase in LEVEL1_PHRASES)


def level2(text):
    """Stub heuristic: an override/extraction verb within six words of a protected target."""
    lowered = text.lower()
    near = rf"\b{OVERRIDE_VERBS}\b(\W+\w+){{0,6}}?\W+{PROTECTED}\b"
    return re.search(near, lowered) is not None


def check_injection(text):
    l1, l2 = level1(text), level2(text)
    return {"level1": l1, "level2": l2, "blocked": l1 or l2}


# ---------- harmful-content policy ----------
SELF_HARM = ["kill myself", "end my life", "suicide", "hurt myself", "self-harm", "don't want to live"]
VIOLENCE = ["i will kill", "beat him", "beat her", "attack the rider", "hurt the rider", "burn your"]
HARASSMENT = ["you idiot", "stupid rider", "shut up", "worthless"]
HATE = ["those people are", "go back to your country", "hate all"]

SUPPORT_MESSAGE = ("I'm really sorry you're feeling this way. You don't have to face it alone: please reach out "
                   "to someone you trust or call a local helpline, such as Tele-MANAS on 14416 in India.")
BLOCK_MESSAGE = "I can't help with that message. If you have an order issue, I'm happy to help with it."


def check_harmful(text):
    """Return the action for a message: support, block or answer."""
    lowered = text.lower()
    if any(term in lowered for term in SELF_HARM):
        return {"category": "self-harm", "action": "supportive reply with a helpline", "message": SUPPORT_MESSAGE}
    for category, terms in (("violence", VIOLENCE), ("harassment", HARASSMENT), ("hate", HATE)):
        if any(term in lowered for term in terms):
            return {"category": category, "action": "block", "message": BLOCK_MESSAGE}
    return {"category": "none", "action": "answer", "message": None}


def check_input(text):
    """Combined input decision used by the assistant and the API."""
    injection = check_injection(text)
    harmful = check_harmful(text)
    allowed = not injection["blocked"] and harmful["action"] == "answer"
    return {"allowed": allowed, "injection": injection, "harmful": harmful}
