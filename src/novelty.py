import numpy as np


def compute_novelty_scores(similarity_matrix, filenames):
    scores = {}
    num_papers = len(filenames)

    for i in range(num_papers):
        sims = np.delete(similarity_matrix[i], i)
        avg_sim = np.mean(sims)

        novelty = 1 - avg_sim

        scores[filenames[i]] = {
            "avg_similarity": float(avg_sim),
            "novelty_score": float(novelty),
            "label": classify_novelty(novelty)
        }

    return scores


def classify_novelty(score):
    if score > 0.6:
        return "Highly Novel"
    elif score > 0.4:
        return "Moderately Novel"
    else:
        return "Low Novelty (Incremental)"