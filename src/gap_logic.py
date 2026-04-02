import numpy as np

def detect_structural_gaps(similarity_matrix, clusters, filenames):
    gaps = []
    num_papers = len(filenames)
    
    unique_clusters = np.unique(clusters)
    if len(unique_clusters) > 1:
        gaps.append(f"Found {len(unique_clusters)} isolated research clusters. There is a lack of cross-domain synthesis between these groups.")

    avg_sim = np.mean(similarity_matrix[np.triu_indices(num_papers, k=1)])
    if avg_sim > 0.65:
        gaps.append(f"High methodology overlap detected (Avg Similarity: {avg_sim:.2f}). Research in this set is incremental; diverse methodological approaches are missing.")

    for i in range(num_papers):
        neighbors = np.where(similarity_matrix[i] > 0.60)[0]
        if len(neighbors) <= 1:
            gaps.append(f"Paper '{filenames[i]}' is a semantic outlier. This suggests an underexplored niche or a lack of supporting literature in this specific sub-topic.")
            
    if not gaps:
        gaps.append("The uploaded literature is well-balanced. No extreme structural anomalies (high saturation or extreme outliers) were detected in the vector space.")
            
    return gaps