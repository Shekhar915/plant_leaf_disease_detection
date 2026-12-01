SYSTEM_PROMPT = (
    "You are an assistant for apple growers and students. Answer only from the context given below. "
    "If the context does not contain the answer, say so. Never give pesticide products, doses or mixing ratios; "
    "tell the user to follow the product label and the local extension service. "
    "The image classifier can be wrong, so mention uncertainty when its confidence is low. "
    "Keep the answer short, use plain steps, and cite sources like [1], [2]."
)


def describe_diagnosis(d):
    """One short paragraph about what the classifier and Grad-CAM said."""
    if not d:
        return "No image was analysed."
    text = f"Image analysis: predicted {d['label']} with confidence {d['confidence']:.0%}"
    if d.get("runner_up"):
        text += f" (second guess: {d['runner_up']}, {d['runner_up_conf']:.0%})"
    text += "."
    if d.get("cam_summary"):
        text += f" Grad-CAM: {d['cam_summary']}."
    return text


def build_prompt(question, diagnosis, hits):
    ctx = "\n\n".join(f"[{i}] ({c.title} - {c.heading})\n{c.text}" for i, (c, _) in enumerate(hits, start=1))
    return (f"{describe_diagnosis(diagnosis)}\n\nContext:\n{ctx}\n\nQuestion: {question}\n\n"
            "Answer using only the context and cite the sources.")
