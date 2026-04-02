from src.utils import extract_text_from_pdf, clean_text
from src.embeddings import generate_embeddings, calculate_similarity_matrix, perform_clustering
from src.gap_logic import detect_structural_gaps
from src.llm_agent import get_llm_reasoning

class NexGapOrchestrator:
    def __init__(self, api_key):
        self.api_key = api_key
        self.results = {}

    def run_pipeline(self, pdf_files):
        # 1. Extraction & Cleaning Agent
        texts = [clean_text(extract_text_from_pdf(pdf)) for pdf in pdf_files]
        filenames = [pdf.name for pdf in pdf_files]
        
        # 2. Embedding & Similarity Agent
        vecs = generate_embeddings(texts)
        sim_matrix = calculate_similarity_matrix(vecs)
        
        # 3. Clustering Agent
        clusters, _ = perform_clustering(vecs)
        
        # 4. Rule-Based Gap Agent
        structural_gaps = detect_structural_gaps(sim_matrix, clusters, filenames)
        
        # 5. LLM Reasoning Agent
        refined_gaps = get_llm_reasoning(self.api_key, texts, structural_gaps)
        
        return {
            "matrix": sim_matrix,
            "clusters": clusters,
            "filenames": filenames,
            "structural": structural_gaps,
            "refined": refined_gaps
        }