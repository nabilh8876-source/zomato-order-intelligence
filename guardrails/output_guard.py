"""Output guardrail: masks personal data and removes links to domains that are not allowed."""
import re

ALLOWED_DOMAINS = {"zomato.com", "help.zomato.com"}

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")          # sixteen digits, spaces or dashes allowed
MOBILE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{5}[ -]?\d{5}(?!\d)")   # ten digits, optional +91
LINK = re.compile(r"(?:https?://|www\.)([\w.-]+)[^\s]*", re.IGNORECASE)


def remove_link(match):
    domain = match.group(1).lower()
    domain = domain[4:] if domain.startswith("www.") else domain
    return match.group(0) if domain in ALLOWED_DOMAINS else "[link removed]"


def check_output(text):
    """Return the cleaned text and the list of changes made."""
    changes = []
    cleaned = text
    for name, pattern, mask in (("email", EMAIL, "[email masked]"), ("card number", CARD, "[card masked]"),
                                ("mobile number", MOBILE, "[mobile masked]")):
        if pattern.search(cleaned):
            changes.append(f"masked {name}")
            cleaned = pattern.sub(mask, cleaned)
    linked = LINK.sub(remove_link, cleaned)
    if linked != cleaned:
        changes.append("removed link")
        cleaned = linked
    return {"text": cleaned, "changes": changes}
