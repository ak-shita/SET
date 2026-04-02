from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

def generate_embeddings(text_list):
    return model.encode(text_list)

def calculate_similarity_matrix(embeddings):
    return cosine_similarity(embeddings)

def perform_clustering(embeddings, n_clusters=3):
    if len(embeddings) < n_clusters:
        n_clusters = len(embeddings)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings)
    return clusters, kmeans.inertia_