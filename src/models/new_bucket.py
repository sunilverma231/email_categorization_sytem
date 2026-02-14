from sklearn.cluster import KMeans
import numpy as np

def create_new_bucket(embeddings, k=3):
    kmeans = KMeans(n_clusters=k, random_state=42)
    clusters = kmeans.fit_predict(embeddings)
    return clusters
