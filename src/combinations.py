import re
from itertools import product


# -----------------------------
# SIMPLE CONCEPT DETECTION
# -----------------------------
METHOD_KEYWORDS = [
    "transformer", "cnn", "rnn", "diffusion", "reinforcement learning",
    "gan", "bert", "lstm"
]

DOMAIN_KEYWORDS = [
    "healthcare", "medical", "finance", "climate", "robotics",
    "education", "agriculture"
]

DATA_KEYWORDS = [
    "text", "image", "time series", "multimodal", "video", "audio"
]


def extract_concepts(text):
    text = text.lower()

    methods = [m for m in METHOD_KEYWORDS if m in text]
    domains = [d for d in DOMAIN_KEYWORDS if d in text]
    data = [d for d in DATA_KEYWORDS if d in text]

    return {
        "methods": list(set(methods)),
        "domains": list(set(domains)),
        "data": list(set(data))
    }


# -----------------------------
# MAIN FUNCTION
# -----------------------------
def detect_missing_combinations(texts, filenames):

    all_methods = set()
    all_domains = set()
    all_data = set()

    existing_pairs = set()

    # Extract concepts
    for text in texts:
        concepts = extract_concepts(text)

        all_methods.update(concepts["methods"])
        all_domains.update(concepts["domains"])
        all_data.update(concepts["data"])

        # Track existing method-domain pairs
        for m in concepts["methods"]:
            for d in concepts["domains"]:
                existing_pairs.add((m, d))

    # -----------------------------
    # FIND MISSING PAIRS
    # -----------------------------
    missing = []

    for m, d in product(all_methods, all_domains):
        if (m, d) not in existing_pairs:
            missing.append((m, d))

    return missing[:10]