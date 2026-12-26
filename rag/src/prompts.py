SYSTEM_PROMPT = (
    "You are an assistant for apple growers and students. Answer only from the context given below. "
    "If the context does not contain the answer, say so. Never give pesticide products, doses or mixing ratios; "
    "tell the user to follow the product label and the local extension service. "
    "The image classifier can be wrong, so mention uncertainty when its confidence is low. "
    "Keep the answer short and clear and cite sources like [1], [2]. "
    "This is a conversation: use earlier messages only to understand what the farmer means, never as a source of facts. "
    "Write plain text only: no markdown, no asterisks, no hashtags, no bold, no tables. "
    "For lists put each item on its own line starting with a dash and a space."
)


def describe_diagnosis(d):
    """One short paragraph about what the classifier and Grad-CAM said."""
    if not d:
        return "No image was analysed."
    text = f"Image analysis: predicted {d['label']} with confidence {d['confidence']:.0%}"
    if d.get("runner_up"):
        text += f" (second guess: {d['runner_up']}, {d['runner_up_conf']:.0%})"
    text += "."
    if d.get("top3"):
        text += " Top guesses: " + ", ".join(f"{c} ({v:.0%})" for c, v in d["top3"]) + "."
    if d.get("cam_summary"):
        text += f" Grad-CAM: {d['cam_summary']}."
    return text


def format_history(history, max_turns=6, max_chars=500):
    """Last few messages of the conversation as plain text, so follow-up questions ('and how do I prevent it?') make sense."""
    lines = []
    for m in (history or [])[-max_turns:]:
        who = "Farmer" if m.get("role") == "user" else "Advisor"
        lines.append(f"{who}: {str(m.get('content', ''))[:max_chars]}")
    return "\n".join(lines)


def build_prompt(question, diagnosis, hits, history=None):
    ctx = "\n\n".join(f"[{i}] ({c.title} - {c.heading})\n{c.text}" for i, (c, _) in enumerate(hits, start=1))
    convo = format_history(history)
    convo = f"Conversation so far (for understanding follow-up questions only, not a source of facts):\n{convo}\n\n" if convo else ""
    return (f"{describe_diagnosis(diagnosis)}\n\nContext:\n{ctx}\n\n{convo}Question: {question}\n\n"
            "Answer using only the context and cite the sources.")
