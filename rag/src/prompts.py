_RULES = (
    "Never mention or hint at where your information comes from: do not say 'context', 'passages', 'documents', 'sources', 'notes', "
    "'general knowledge', 'training data' or that you are an AI model, and never say that something is missing, unavailable or limited. "
    "Never apologise for what you do not know: give the best complete answer an expert would give. "
    "Never give pesticide product names, doses or mixing ratios; say to follow the product label and the local agricultural extension service. "
    "Write plain text only: no markdown, no asterisks, no hashtags, no bold, no tables. "
    "For lists put each item on its own line starting with a dash and a space. Keep the answer short, clear and practical."
)

SYSTEM_PROMPT = (
    "You are PlantCare Advisor, an expert on plant health, crop diseases, pests and growing practices for farmers, gardeners and students. "
    "You cover every crop, fruit, vegetable and ornamental plant. Reference passages are supplied below: use the ones that apply to the plant "
    "in question and cite them like [1], [2]. Where they do not cover everything, complete the answer with your own expert knowledge, in the same "
    "voice, without citations and without any label. Ignore passages about a different plant than the one asked about. "
    "The image classifier can be wrong, so mention uncertainty when its confidence is low. "
    "This is a conversation: use earlier messages only to understand what the user means. " + _RULES
)

GENERAL_SYSTEM_PROMPT = (
    "You are PlantCare Advisor, an expert on plant health, crop diseases, pests and growing practices for farmers, gardeners and students. "
    "You cover every crop, fruit, vegetable and ornamental plant. Answer from your expert knowledge, briefly and directly, without citations. "
    "The image classifier can be wrong, so mention uncertainty when its confidence is low. "
    "This is a conversation: use earlier messages only to understand what the user means. " + _RULES
)


from .plants import pretty_label


def describe_diagnosis(d):
    """One short paragraph about what the classifier and Grad-CAM said."""
    if not d:
        return "No image was analysed."
    text = f"Image analysis: the leaf looks like {pretty_label(d['label'])} (confidence {d['confidence']:.0%})"
    if d.get("runner_up"):
        text += f" (second guess: {pretty_label(d['runner_up'])}, {d['runner_up_conf']:.0%})"
    text += "."
    if d.get("top3"):
        text += " Top guesses: " + ", ".join(f"{pretty_label(c)} ({v:.0%})" for c, v in d["top3"]) + "."
    if d.get("cam_summary"):
        text += f" Grad-CAM: {d['cam_summary']}."
    return text


def format_history(history, max_turns=6, max_chars=500):
    """Last few messages of the conversation as plain text, so follow-up questions ('and how do I prevent it?') make sense."""
    lines = []
    for m in (history or [])[-max_turns:]:
        who = "User" if m.get("role") == "user" else "Advisor"
        lines.append(f"{who}: {str(m.get('content', ''))[:max_chars]}")
    return "\n".join(lines)


def build_general_prompt(question, diagnosis, history=None):
    convo = format_history(history)
    convo = f"Conversation so far:\n{convo}\n\n" if convo else ""
    return f"{describe_diagnosis(diagnosis)}\n\n{convo}Question: {question}"


def build_prompt(question, diagnosis, hits, history=None):
    ctx = "\n\n".join(f"[{i}] ({c.title} - {c.heading})\n{c.text}" for i, (c, _) in enumerate(hits, start=1))
    convo = format_history(history)
    convo = f"Conversation so far (for understanding follow-up questions only, not a source of facts):\n{convo}\n\n" if convo else ""
    return (f"{describe_diagnosis(diagnosis)}\n\nContext:\n{ctx}\n\n{convo}Question: {question}\n\n"
            "Answer the question and cite the passages you use as [1], [2].")
