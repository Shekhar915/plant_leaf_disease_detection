"""Plant names: which plant a question or a classifier label is about, and readable label text."""
import re

# plants the photo classifier knows (first words of the PlantWild class names) plus other common crops
PLANTS = [
    "apple", "banana", "basil", "bean", "bell pepper", "blueberry", "broccoli", "cabbage", "carrot", "cauliflower", "celery",
    "cherry", "citrus", "coffee", "corn", "cucumber", "eggplant", "garlic", "ginger", "grape", "grapevine", "lettuce", "maple",
    "peach", "plum", "potato", "raspberry", "rice", "soybean", "squash", "strawberry", "tobacco", "tomato", "zucchini",
    "wheat", "barley", "maize", "mango", "orange", "lemon", "lime", "pear", "papaya", "pineapple", "guava", "pomegranate", "olive",
    "avocado", "cotton", "sugarcane", "tea", "onion", "spinach", "pumpkin", "melon", "watermelon", "chilli", "chili", "pepper",
    "okra", "peanut", "groundnut", "sunflower", "mustard", "cocoa", "coconut", "palm", "rose", "mint", "oak", "pine", "lentil",
    "chickpea", "pea", "radish", "turnip", "beetroot", "kale", "apricot", "walnut", "almond", "fig", "date", "jute", "sorghum",
]
_PLANT_RX = re.compile(r"\b(" + "|".join(sorted((re.escape(p) for p in PLANTS), key=len, reverse=True)) + r")(?:e?s)?\b", re.I)
_SYNONYM = {"maize": "corn", "chili": "chilli", "grapevine": "grape", "groundnut": "peanut", "crabapple": "apple"}

PLANT_TOPIC = re.compile(
    r"\b(plants?|crops?|leaf|leaves|tree|trees|fruits?|vegetables?|garden|gardening|farm|farming|farmer|orchard|vineyard|field|seeds?|seedlings?|"
    r"soil|compost|fertili[sz]er|manure|irrigation|watering|harvest|pruning|prune|grafting|weeds?|pests?|insects?|aphids?|mites?|"
    r"disease|diseases|blight|rust|mildew|mold|mould|rot|scab|canker|wilt|spots?|lesions?|fungus|fungal|bacterial|viral|virus|mosaic|"
    r"smut|blast|anthracnose|nematodes?|deficiency|yellowing|flowers?|roots?|stems?|growing|grow|spray|sprays|organic|greenhouse|"
    r"cedar|juniper|crab ?apple)\b", re.I)


def plant_in(text):
    """The first plant named in the text, e.g. 'tomato', or None."""
    m = _PLANT_RX.search(text or "")
    if not m:
        return None
    name = m.group(1).lower()
    return _SYNONYM.get(name, name)


def plant_of_label(label):
    """'tomato late blight' -> 'tomato'; unknown labels -> None."""
    label = str(label).replace("___", " ").replace("_", " ")
    for p in sorted(PLANTS, key=len, reverse=True):
        if label.lower().startswith(p):
            return _SYNONYM.get(p, p)
    return None


def pretty_label(label):
    """'apple leaf' -> 'healthy apple leaf', 'Apple___Black_rot' -> 'apple black rot', 'tomato late blight' stays."""
    text = str(label).replace("___", " ").replace("_", " ").strip().lower()
    if text.endswith(" leaf") and text.count(" ") == 1 or text in ("bell pepper leaf",) or text.endswith(" healthy"):
        text = "healthy " + text.replace(" healthy", "")
    return text


def is_healthy(label):
    return pretty_label(label).startswith("healthy")
