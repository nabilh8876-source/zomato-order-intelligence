"""Ticket triage and grounded policy answers, built on app.llm (the stub) and app.retrieval."""
import json
from pathlib import Path

from app import llm, retrieval
from guardrails.input_guard import check_input
from guardrails.output_guard import check_output

REFUSAL = "I don't have information about that. Please contact support."
BEST_RETRIEVER = "dense"         # the best retriever (highest MRR) in the Part D comparison
SIMILARITY_THRESHOLD = 0.30      # chosen by the threshold sweep in the Part D script


def load_prompt(name):
    return Path("prompts", name).read_text(encoding="utf-8")


def classify_ticket(text, prompt):
    """Return one of the six labels, or None when the model's output is not a valid label."""
    raw = llm.generate_triage(prompt.replace("{ticket}", text), text)
    try:
        label = json.loads(raw).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in llm.LABELS else None


def answer(question, threshold=SIMILARITY_THRESHOLD):
    """Input guard -> retrieval -> similarity guard -> generation -> output guard."""
    guards = {"input": check_input(question)}
    if not guards["input"]["allowed"]:
        harmful = guards["input"]["harmful"]
        message = harmful["message"] or "I can't help with that request. Please contact support."
        return {"answer": message, "refused": True, "sources": [], "guardrails": guards}

    results = retrieval.RETRIEVERS[BEST_RETRIEVER](question, k=3)
    top_similarity = float(retrieval.dense_scores(question).max())
    guards["similarity"] = {"top_dense_similarity": round(top_similarity, 4), "threshold": threshold,
                            "passed": top_similarity >= threshold}
    if top_similarity < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": guards}

    sources = [doc_id for doc_id, _ in results]
    context = [retrieval.policy_text(doc_id) for doc_id in sources]
    prompt = load_prompt("rag_answer.txt").replace("{context}", "\n".join(context)).replace("{question}", question)
    generated = llm.generate_answer(prompt, context)
    guards["output"] = check_output(generated)
    return {"answer": guards["output"]["text"], "refused": False, "sources": sources, "guardrails": guards}
