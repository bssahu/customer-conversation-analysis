"""
Clustering Module for Customer Conversations
Uses advanced clustering algorithms to group similar conversations
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import hdbscan
import umap
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConversationClusterer:
    """Advanced clustering for customer conversations using multiple algorithms"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.clustering_config = config.get('clustering', {})
        self.algorithm = self.clustering_config.get('algorithm', 'hdbscan')
        
        # Initialize clustering parameters
        self.min_cluster_size = self.clustering_config.get('min_cluster_size', 50)
        self.min_samples = self.clustering_config.get('min_samples', 10)
        self.cluster_selection_epsilon = self.clustering_config.get('cluster_selection_epsilon', 0.1)
        
        # UMAP parameters
        self.umap_config = self.clustering_config.get('umap', {})
        self.n_neighbors = self.umap_config.get('n_neighbors', 15)
        self.n_components = self.umap_config.get('n_components', 2)
        self.min_dist = self.umap_config.get('min_dist', 0.1)
        self.metric = self.umap_config.get('metric', 'cosine')
        
        # Results storage
        self.embeddings = None
        self.reduced_embeddings = None
        self.cluster_labels = None
        self.cluster_centers = None
        self.clustering_metrics = {}
        
        logger.info(f"Initialized ConversationClusterer with algorithm: {self.algorithm}")

    def prepare_embeddings(self, conversations: List[Dict[str, Any]], vector_store) -> np.ndarray:
        """Prepare embeddings for clustering from vector store"""
        try:
            logger.info("Preparing embeddings for clustering...")
            
            # Get all embeddings from vector store
            all_points = []
            offset = 0
            limit = 1000
            
            while True:
                results = vector_store.client.scroll(
                    collection_name=vector_store.collection_name,
                    offset=offset,
                    limit=limit
                )
                
                if not results[0]:
                    break
                
                all_points.extend(results[0])
                offset += limit
                
                if len(results[0]) < limit:
                    break
            
            # Extract embeddings and metadata
            embeddings = []
            metadata_list = []
            
            for point in all_points:
                embeddings.append(point.vector)
                metadata_list.append(point.payload)
            
            self.embeddings = np.array(embeddings)
            self.metadata = metadata_list
            
            logger.info(f"Prepared {len(embeddings)} embeddings with shape {self.embeddings.shape}")
            return self.embeddings
            
        except Exception as e:
            logger.error(f"Error preparing embeddings: {e}")
            raise

    def reduce_dimensionality(self, embeddings: np.ndarray) -> np.ndarray:
        """Reduce dimensionality using UMAP for better clustering"""
        try:
            logger.info("Reducing dimensionality with UMAP...")
            
            # Initialize UMAP
            umap_reducer = umap.UMAP(
                n_neighbors=self.n_neighbors,
                n_components=self.n_components,
                min_dist=self.min_dist,
                metric=self.metric,
                random_state=42
            )
            
            # Fit and transform
            self.reduced_embeddings = umap_reducer.fit_transform(embeddings)
            
            logger.info(f"Reduced embeddings from {embeddings.shape[1]} to {self.reduced_embeddings.shape[1]} dimensions")
            return self.reduced_embeddings
            
        except Exception as e:
            logger.error(f"Error reducing dimensionality: {e}")
            raise

    def perform_clustering(self, embeddings: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Perform clustering using the specified algorithm"""
        try:
            logger.info(f"Performing clustering with algorithm: {self.algorithm}")
            
            if self.algorithm == 'hdbscan':
                return self._hdbscan_clustering(embeddings)
            elif self.algorithm == 'kmeans':
                return self._kmeans_clustering(embeddings)
            elif self.algorithm == 'dbscan':
                return self._dbscan_clustering(embeddings)
            else:
                raise ValueError(f"Unsupported clustering algorithm: {self.algorithm}")
                
        except Exception as e:
            logger.error(f"Error performing clustering: {e}")
            raise

    def _hdbscan_clustering(self, embeddings: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Perform HDBSCAN clustering"""
        logger.info("Running HDBSCAN clustering...")
        
        # Initialize HDBSCAN
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            metric='euclidean' if self.reduced_embeddings is not None else 'cosine'
        )
        
        # Fit clustering
        cluster_labels = clusterer.fit_predict(embeddings)
        
        # Get clustering results
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        n_noise = list(cluster_labels).count(-1)
        
        # Calculate metrics
        metrics = {
            'algorithm': 'hdbscan',
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
            'n_total_points': len(embeddings),
            'clustering_parameters': {
                'min_cluster_size': self.min_cluster_size,
                'min_samples': self.min_samples,
                'cluster_selection_epsilon': self.cluster_selection_epsilon
            }
        }
        
        # Calculate silhouette score if more than 1 cluster
        if n_clusters > 1:
            try:
                silhouette_avg = silhouette_score(embeddings, cluster_labels)
                metrics['silhouette_score'] = silhouette_avg
            except:
                metrics['silhouette_score'] = None
        
        logger.info(f"HDBSCAN clustering completed: {n_clusters} clusters, {n_noise} noise points")
        return cluster_labels, metrics

    def _kmeans_clustering(self, embeddings: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Perform K-means clustering"""
        logger.info("Running K-means clustering...")
        
        # Determine optimal number of clusters using elbow method
        inertias = []
        silhouette_scores = []
        K_range = range(2, min(21, len(embeddings) // 10))
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(embeddings)
            inertias.append(kmeans.inertia_)
            
            if k > 1:
                try:
                    score = silhouette_score(embeddings, kmeans.labels_)
                    silhouette_scores.append(score)
                except:
                    silhouette_scores.append(0)
            else:
                silhouette_scores.append(0)
        
        # Find optimal K (elbow method + silhouette score)
        optimal_k = self._find_optimal_k(K_range, inertias, silhouette_scores)
        
        # Perform final clustering with optimal K
        final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        cluster_labels = final_kmeans.fit_predict(embeddings)
        
        # Calculate metrics
        metrics = {
            'algorithm': 'kmeans',
            'n_clusters': optimal_k,
            'inertia': final_kmeans.inertia_,
            'n_total_points': len(embeddings),
            'clustering_parameters': {
                'n_clusters': optimal_k,
                'random_state': 42
            },
            'elbow_analysis': {
                'k_range': list(K_range),
                'inertias': inertias,
                'silhouette_scores': silhouette_scores
            }
        }
        
        # Calculate silhouette score
        if optimal_k > 1:
            try:
                silhouette_avg = silhouette_score(embeddings, cluster_labels)
                metrics['silhouette_score'] = silhouette_avg
            except:
                metrics['silhouette_score'] = None
        
        logger.info(f"K-means clustering completed: {optimal_k} clusters")
        return cluster_labels, metrics

    def _dbscan_clustering(self, embeddings: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Perform DBSCAN clustering"""
        logger.info("Running DBSCAN clustering...")
        
        # Initialize DBSCAN
        clusterer = DBSCAN(
            eps=0.5,
            min_samples=self.min_samples,
            metric='euclidean' if self.reduced_embeddings is not None else 'cosine'
        )
        
        # Fit clustering
        cluster_labels = clusterer.fit_predict(embeddings)
        
        # Get clustering results
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        n_noise = list(cluster_labels).count(-1)
        
        # Calculate metrics
        metrics = {
            'algorithm': 'dbscan',
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
            'n_total_points': len(embeddings),
            'clustering_parameters': {
                'eps': 0.5,
                'min_samples': self.min_samples
            }
        }
        
        # Calculate silhouette score if more than 1 cluster
        if n_clusters > 1:
            try:
                silhouette_avg = silhouette_score(embeddings, cluster_labels)
                metrics['silhouette_score'] = silhouette_avg
            except:
                metrics['silhouette_score'] = None
        
        logger.info(f"DBSCAN clustering completed: {n_clusters} clusters, {n_noise} noise points")
        return cluster_labels, metrics

    def _find_optimal_k(self, K_range: range, inertias: List[float], silhouette_scores: List[float]) -> int:
        """Find optimal number of clusters using elbow method and silhouette score"""
        # Simple elbow method
        if len(inertias) < 2:
            return 2
        
        # Calculate second derivative (rate of change of rate of change)
        second_derivative = []
        for i in range(1, len(inertias) - 1):
            second_derivative.append(inertias[i-1] - 2*inertias[i] + inertias[i+1])
        
        # Find elbow point (maximum second derivative)
        if second_derivative:
            elbow_idx = np.argmax(second_derivative) + 1
            elbow_k = K_range[elbow_idx]
        else:
            elbow_k = K_range[0]
        
        # Consider silhouette score as well
        if silhouette_scores:
            best_silhouette_idx = np.argmax(silhouette_scores)
            best_silhouette_k = K_range[best_silhouette_idx]
            
            # Choose the better of the two (or average)
            if abs(elbow_k - best_silhouette_k) <= 2:
                optimal_k = (elbow_k + best_silhouette_k) // 2
            else:
                optimal_k = best_silhouette_k
        else:
            optimal_k = elbow_k
        
        return max(2, optimal_k)

    def analyze_clusters(self, cluster_labels: np.ndarray, metadata: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze the clustering results and extract insights"""
        try:
            logger.info("Analyzing clustering results...")
            
            # Store cluster labels
            self.cluster_labels = cluster_labels
            
            # Create DataFrame for analysis
            df = pd.DataFrame(metadata)
            df['cluster'] = cluster_labels
            
            # Basic cluster statistics
            cluster_stats = {}
            for cluster_id in set(cluster_labels):
                if cluster_id == -1:  # Noise points
                    continue
                
                cluster_data = df[df['cluster'] == cluster_id]
                
                cluster_stats[cluster_id] = {
                    'size': len(cluster_data),
                    'topics': Counter(cluster_data['topic'].tolist()).most_common(3),
                    'categories': Counter(cluster_data['category'].tolist()).most_common(3),
                    'priorities': Counter(cluster_data['priority'].tolist()).most_common(),
                    'avg_duration': cluster_data['total_duration_minutes'].mean(),
                    'avg_satisfaction': cluster_data['satisfaction_score'].mean(),
                    'total_duration_hours': cluster_data['total_duration_minutes'].sum() / 60,
                    'conversation_ids': cluster_data['conversation_id'].tolist()
                }
            
            # Overall statistics
            overall_stats = {
                'total_conversations': len(df),
                'total_clusters': len([c for c in set(cluster_labels) if c != -1]),
                'noise_points': len(df[df['cluster'] == -1]),
                'cluster_distribution': df['cluster'].value_counts().to_dict(),
                'avg_cluster_size': df[df['cluster'] != -1]['cluster'].value_counts().mean(),
                'total_duration_hours': df['total_duration_minutes'].sum() / 60
            }
            
            # Topic analysis per cluster
            topic_analysis = {}
            for cluster_id, stats in cluster_stats.items():
                topic_analysis[cluster_id] = {
                    'dominant_topic': stats['topics'][0][0] if stats['topics'] else 'unknown',
                    'topic_distribution': dict(stats['topics']),
                    'total_duration_hours': stats['total_duration_hours']
                }
            
            analysis_results = {
                'cluster_statistics': cluster_stats,
                'overall_statistics': overall_stats,
                'topic_analysis': topic_analysis,
                'clustering_metrics': self.clustering_metrics
            }
            
            logger.info(f"Cluster analysis completed: {overall_stats['total_clusters']} clusters analyzed")
            return analysis_results
            
        except Exception as e:
            logger.error(f"Error analyzing clusters: {e}")
            raise

    def visualize_clusters(self, output_dir: str = "reports") -> Dict[str, str]:
        """Generate visualizations for the clustering results"""
        try:
            logger.info("Generating cluster visualizations...")
            
            os.makedirs(output_dir, exist_ok=True)
            plot_files = {}
            
            if self.reduced_embeddings is not None and self.cluster_labels is not None:
                # UMAP visualization
                plt.figure(figsize=(12, 8))
                
                # Create scatter plot
                scatter = plt.scatter(
                    self.reduced_embeddings[:, 0], 
                    self.reduced_embeddings[:, 1], 
                    c=self.cluster_labels, 
                    cmap='tab20',
                    alpha=0.7,
                    s=20
                )
                
                plt.title('Conversation Clusters (UMAP Reduction)', fontsize=16)
                plt.xlabel('UMAP Component 1', fontsize=12)
                plt.ylabel('UMAP Component 2', fontsize=12)
                
                # Add legend for clusters
                legend1 = plt.legend(*scatter.legend_elements(), title="Clusters")
                plt.gca().add_artist(legend1)
                
                # Add noise points legend if any
                if -1 in self.cluster_labels:
                    noise_points = plt.scatter([], [], c='black', alpha=0.7, s=20, label='Noise')
                    plt.legend([noise_points], ['Noise Points'])
                
                plt.tight_layout()
                
                umap_file = os.path.join(output_dir, "cluster_umap_visualization.png")
                plt.savefig(umap_file, dpi=300, bbox_inches='tight')
                plt.close()
                plot_files['umap_visualization'] = umap_file
                
                # Cluster size distribution
                plt.figure(figsize=(10, 6))
                cluster_counts = pd.Series(self.cluster_labels).value_counts()
                if -1 in cluster_counts:
                    cluster_counts = cluster_counts.drop(-1)  # Remove noise points
                
                plt.bar(range(len(cluster_counts)), cluster_counts.values)
                plt.title('Cluster Size Distribution', fontsize=16)
                plt.xlabel('Cluster ID', fontsize=12)
                plt.ylabel('Number of Conversations', fontsize=12)
                plt.xticks(range(len(cluster_counts)), [f'Cluster {i}' for i in cluster_counts.index])
                
                plt.tight_layout()
                
                size_file = os.path.join(output_dir, "cluster_size_distribution.png")
                plt.savefig(size_file, dpi=300, bbox_inches='tight')
                plt.close()
                plot_files['size_distribution'] = size_file
            
            logger.info(f"Generated {len(plot_files)} visualization files")
            return plot_files
            
        except Exception as e:
            logger.error(f"Error generating visualizations: {e}")
            return {}

    def export_cluster_results(self, analysis_results: Dict[str, Any], output_dir: str = "reports") -> str:
        """Export clustering results to JSON file"""
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"cluster_analysis_{timestamp}.json"
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w') as f:
                json.dump(analysis_results, f, indent=2, default=str)
            
            logger.info(f"Exported cluster results to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error exporting cluster results: {e}")
            raise

if __name__ == "__main__":
    # Example usage
    config = {
        'clustering': {
            'algorithm': 'hdbscan',
            'min_cluster_size': 50,
            'min_samples': 10,
            'umap': {
                'n_neighbors': 15,
                'n_components': 2,
                'min_dist': 0.1,
                'metric': 'cosine'
            }
        }
    }
    
    clusterer = ConversationClusterer(config)
    print("ConversationClusterer initialized successfully")
