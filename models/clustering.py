import torch
import torch.nn as nn
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.linalg import eigvals

class AdaptiveClustering(nn.Module):
    def __init__(self, embed_dim, max_clusters=50, min_clusters=5):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_clusters = max_clusters
        self.min_clusters = min_clusters
        
    def estimate_clusters_silhouette(self, features, max_iter=10):
        """Estimate optimal clusters using silhouette score"""
        features_np = features.detach().cpu().numpy()
        best_k = self.min_clusters
        best_score = -1
        
        for k in range(self.min_clusters, min(self.max_clusters, len(features_np))):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(features_np)
                score = silhouette_score(features_np, labels)
                
                if score > best_score:
                    best_score = score
                    best_k = k
            except:
                continue
                
        return best_k
    
    def estimate_clusters_eigengap(self, features):
        """Estimate optimal clusters using eigengap heuristic"""
        features_np = features.detach().cpu().numpy()
        
        # Compute similarity matrix
        from sklearn.metrics.pairwise import cosine_similarity
        sim_matrix = cosine_similarity(features_np)
        
        # Compute Laplacian
        degree_matrix = np.diag(np.sum(sim_matrix, axis=1))
        laplacian = degree_matrix - sim_matrix
        
        # Compute eigenvalues
        eigenvals = eigvals(laplacian)
        eigenvals = np.sort(np.real(eigenvals))
        
        # Find largest eigengap
        gaps = np.diff(eigenvals)
        optimal_k = np.argmax(gaps[:self.max_clusters-1]) + 1
        
        return max(self.min_clusters, min(optimal_k, self.max_clusters))
    
    def forward(self, features, method='silhouette', fixed_k=None):
        """
        Args:
            features: [B*H*W, D] pixel features
            method: 'silhouette', 'eigengap', or 'fixed'
            fixed_k: number of clusters if method='fixed'
        """
        if fixed_k is not None:
            n_clusters = fixed_k
        elif method == 'silhouette':
            n_clusters = self.estimate_clusters_silhouette(features)
        elif method == 'eigengap':
            n_clusters = self.estimate_clusters_eigengap(features)
        else:
            n_clusters = 30  # Default
        
        # Perform clustering
        features_np = features.detach().cpu().numpy()
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features_np)
        
        # Convert to tensor
        cluster_labels = torch.from_numpy(cluster_labels).to(features.device)
        centroids = torch.from_numpy(kmeans.cluster_centers_).to(features.device)
        
        return cluster_labels, centroids, n_clusters