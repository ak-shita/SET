from src.utils import extract_text_from_pdf, clean_text
from src.embeddings import generate_embeddings, calculate_similarity_matrix, perform_clustering
from src.gap_logic import detect_structural_gaps
from src.llm_agent import get_llm_reasoning

# NEW IMPORTS
from src.novelty import compute_novelty_scores
from src.combinations import detect_missing_combinations


class NexGapOrchestrator:
    def __init__(self, api_key):
        self.api_key = api_key

    def run_pipeline(self, pdf_files):
        texts = [clean_text(extract_text_from_pdf(pdf)) for pdf in pdf_files]
        filenames = [pdf.name for pdf in pdf_files]

        vecs = generate_embeddings(texts)
        sim_matrix = calculate_similarity_matrix(vecs)

        clusters, _ = perform_clustering(vecs)

        structural_gaps = detect_structural_gaps(sim_matrix, clusters, filenames)

        refined_gaps = get_llm_reasoning(self.api_key, texts, structural_gaps)

        # NEW FEATURES
        novelty_scores = compute_novelty_scores(sim_matrix, filenames)
        missing_combos = detect_missing_combinations(texts, filenames)

        return {
            "matrix": sim_matrix,
            "clusters": clusters,
            "filenames": filenames,
            "structural": structural_gaps,
            "refined": refined_gaps,
            "novelty": novelty_scores,
            "missing_combinations": missing_combos
        }