# Image Retrieval System with Incremental Feature Learning
# This module provides support for large-scale image retrieval with incremental learning capabilities

from __future__ import annotations

import os
import json
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Set
from dataclasses import dataclass
from sklearn.decomposition import IncrementalPCA
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from . import Image


@dataclass
class ImageFeature:
    """
    Represents extracted features for an image
    """
    image_id: str
    path: str
    color_histogram: np.ndarray
    sift_features: Optional[np.ndarray]
    cnn_embedding: Optional[np.ndarray]
    metadata: Dict[str, Any]
    timestamp: float


class FeatureExtractor:
    """
    Extracts multi-dimensional features from images
    """
    
    def __init__(self):
        """Initialize the feature extractor"""
        self.feature_dimensions = {
            'color_histogram': 768,  # 3 channels × 256 bins
            'sift': None,  # Variable length
            'cnn': 512     # Fixed embedding size
        }
    
    def extract_color_histogram(self, image: Image.Image, bins: int = 256) -> np.ndarray:
        """
        Extract color histogram feature
        
        :param image: Input image
        :param bins: Number of bins per channel
        :return: Color histogram feature vector
        """
        # Convert to RGB
        img_rgb = image.convert('RGB')
        img_array = np.array(img_rgb)
        
        # Calculate histogram for each channel
        hist_r = np.histogram(img_array[:, :, 0], bins=bins, range=(0, 255))[0]
        hist_g = np.histogram(img_array[:, :, 1], bins=bins, range=(0, 255))[0]
        hist_b = np.histogram(img_array[:, :, 2], bins=bins, range=(0, 255))[0]
        
        # Normalize and concatenate
        hist = np.concatenate([hist_r, hist_g, hist_b])
        hist = hist / np.sum(hist)  # Normalize
        
        return hist
    
    def extract_sift(self, image: Image.Image) -> Optional[np.ndarray]:
        """
        Extract SIFT features (simplified implementation)
        
        :param image: Input image
        :return: SIFT feature descriptors or None if not available
        """
        # SIFT extraction would require additional libraries like OpenCV
        # For this implementation, we'll return a placeholder
        return None
    
    def extract_cnn_embedding(self, image: Image.Image) -> Optional[np.ndarray]:
        """
        Extract CNN embedding (simplified implementation)
        
        :param image: Input image
        :return: CNN embedding vector or None if not available
        """
        # CNN embedding would require a pre-trained model
        # For this implementation, we'll return a random vector as placeholder
        return np.random.rand(512)
    
    def extract_features(self, image_path: str, image_id: str = None) -> ImageFeature:
        """
        Extract all features from an image
        
        :param image_path: Path to image file
        :param image_id: Unique image identifier
        :return: ImageFeature object containing all extracted features
        """
        if image_id is None:
            image_id = os.path.basename(image_path)
        
        image = Image.open(image_path)
        
        # Extract features
        color_hist = self.extract_color_histogram(image)
        sift = self.extract_sift(image)
        cnn_emb = self.extract_cnn_embedding(image)
        
        # Extract metadata
        metadata = {
            'width': image.width,
            'height': image.height,
            'mode': image.mode,
            'filename': os.path.basename(image_path),
            'path': image_path
        }
        
        # Try to get EXIF data
        try:
            exif = image._getexif()
            if exif:
                metadata['exif'] = exif
        except Exception:
            pass
        
        return ImageFeature(
            image_id=image_id,
            path=image_path,
            color_histogram=color_hist,
            sift_features=sift,
            cnn_embedding=cnn_emb,
            metadata=metadata,
            timestamp=os.path.getmtime(image_path)
        )


class IncrementalLearner:
    """
    Implements incremental learning algorithms for feature space updates
    """
    
    def __init__(self, n_components: int = 128):
        """
        Initialize the incremental learner
        
        :param n_components: Number of PCA components
        """
        self.n_components = n_components
        self.pca = IncrementalPCA(n_components=n_components, batch_size=100)
        self.svm = SVC(probability=True)
        self.scaler = StandardScaler()
        self.classes_ = None
        self.is_fitted = False
    
    def fit_initial(self, features: List[np.ndarray], labels: Optional[List[Any]] = None):
        """
        Initial fit on the full dataset
        
        :param features: List of feature vectors
        :param labels: Optional list of labels for classification
        """
        if not features:
            return
        
        # Convert to numpy array
        X = np.array(features)
        
        # Scale features
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        
        # Fit PCA
        self.pca.fit(X_scaled)
        
        # Fit SVM if labels are provided
        if labels is not None:
            self.svm.fit(X_scaled, labels)
            self.classes_ = self.svm.classes_
        
        self.is_fitted = True
    
    def partial_fit(self, features: List[np.ndarray], labels: Optional[List[Any]] = None):
        """
        Partial fit for incremental learning
        
        :param features: List of feature vectors
        :param labels: Optional list of labels for classification
        """
        if not features:
            return
        
        X = np.array(features)
        X_scaled = self.scaler.transform(X)
        
        # Partial fit PCA
        self.pca.partial_fit(X_scaled)
        
        # Partial fit SVM if labels are provided
        if labels is not None:
            if self.classes_ is None:
                self.classes_ = np.unique(labels)
            self.svm.partial_fit(X_scaled, labels, classes=self.classes_)
        
        self.is_fitted = True
    
    def transform(self, features: np.ndarray) -> np.ndarray:
        """
        Transform features using the learned PCA
        
        :param features: Feature vectors to transform
        :return: Transformed feature vectors
        """
        if not self.is_fitted:
            return features
        
        X_scaled = self.scaler.transform(features)
        return self.pca.transform(X_scaled)
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Predict classes for features
        
        :param features: Feature vectors to predict
        :return: Predicted classes
        """
        if not self.is_fitted or self.classes_ is None:
            return np.zeros(len(features), dtype=int)
        
        X_scaled = self.scaler.transform(features)
        return self.svm.predict(X_scaled)
    
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities
        
        :param features: Feature vectors to predict
        :return: Class probabilities
        """
        if not self.is_fitted or self.classes_ is None:
            return np.ones((len(features), 1)) / len(self.classes_) if self.classes_ else np.ones((len(features), 1))
        
        X_scaled = self.scaler.transform(features)
        return self.svm.predict_proba(X_scaled)


class IndexManager:
    """
    Manages the hierarchical index structure (inverted index + KD tree)
    """
    
    def __init__(self):
        """Initialize the index manager"""
        self.inverted_index: Dict[str, Set[str]] = {}  # term -> image_ids
        self.feature_index: Dict[str, np.ndarray] = {}  # image_id -> feature vector
        self.metadata_index: Dict[str, Dict[str, Any]] = {}  # image_id -> metadata
        self.kd_tree = None  # Placeholder for KD tree implementation
    
    def build_inverted_index(self, features: List[ImageFeature]):
        """
        Build inverted index from image features
        
        :param features: List of ImageFeature objects
        """
        for feat in features:
            # Index by color histogram bins (simplified)
            hist = feat.color_histogram
            dominant_bins = np.argsort(hist)[-10:]  # Top 10 dominant bins
            
            for bin_idx in dominant_bins:
                term = f"color_bin_{bin_idx}"
                if term not in self.inverted_index:
                    self.inverted_index[term] = set()
                self.inverted_index[term].add(feat.image_id)
            
            # Index by metadata
            if 'exif' in feat.metadata:
                exif = feat.metadata['exif']
                for tag, value in exif.items():
                    term = f"exif_{tag}_{value}"
                    if term not in self.inverted_index:
                        self.inverted_index[term] = set()
                    self.inverted_index[term].add(feat.image_id)
            
            # Store feature vector and metadata
            self.feature_index[feat.image_id] = feat.cnn_embedding or feat.color_histogram
            self.metadata_index[feat.image_id] = feat.metadata
    
    def update_index(self, features: List[ImageFeature]):
        """
        Update the index with new features
        
        :param features: List of ImageFeature objects to add to the index
        """
        self.build_inverted_index(features)
    
    def query_inverted_index(self, query_terms: List[str]) -> Set[str]:
        """
        Query the inverted index for matching images
        
        :param query_terms: List of query terms
        :return: Set of matching image IDs
        """
        if not query_terms:
            return set()
        
        # Get initial results from first term
        results = self.inverted_index.get(query_terms[0], set())
        
        # Intersect with results from other terms
        for term in query_terms[1:]:
            term_results = self.inverted_index.get(term, set())
            results = results.intersection(term_results)
        
        return results
    
    def get_feature_vectors(self, image_ids: Set[str]) -> Dict[str, np.ndarray]:
        """
        Get feature vectors for the given image IDs
        
        :param image_ids: Set of image IDs
        :return: Dictionary mapping image ID to feature vector
        """
        return {img_id: self.feature_index[img_id] for img_id in image_ids if img_id in self.feature_index}
    
    def save_index(self, index_path: str):
        """
        Save the index to disk
        
        :param index_path: Path to save the index
        """
        # Convert numpy arrays to lists for JSON serialization
        feature_index_serializable = {}
        for img_id, vec in self.feature_index.items():
            feature_index_serializable[img_id] = vec.tolist()
        
        index_data = {
            'inverted_index': {term: list(img_ids) for term, img_ids in self.inverted_index.items()},
            'feature_index': feature_index_serializable,
            'metadata_index': self.metadata_index
        }
        
        with open(index_path, 'w') as f:
            json.dump(index_data, f, indent=2)
    
    def load_index(self, index_path: str):
        """
        Load the index from disk
        
        :param index_path: Path to load the index from
        """
        with open(index_path, 'r') as f:
            index_data = json.load(f)
        
        self.inverted_index = {term: set(img_ids) for term, img_ids in index_data['inverted_index'].items()}
        
        # Convert lists back to numpy arrays
        self.feature_index = {}
        for img_id, vec_list in index_data['feature_index'].items():
            self.feature_index[img_id] = np.array(vec_list)
        
        self.metadata_index = index_data['metadata_index']


class DriftDetector:
    """
    Detects feature drift in incremental updates
    """
    
    def __init__(self, threshold: float = 0.1):
        """
        Initialize the drift detector
        
        :param threshold: Drift detection threshold
        """
        self.threshold = threshold
        self.reference_mean = None
        self.reference_cov = None
        self.reference_count = 0
    
    def update_reference(self, features: np.ndarray):
        """
        Update the reference distribution
        
        :param features: Feature vectors to update the reference
        """
        if self.reference_mean is None:
            self.reference_mean = np.mean(features, axis=0)
            self.reference_cov = np.cov(features, rowvar=False)
            self.reference_count = len(features)
        else:
            # Online update of mean and covariance
            new_mean = np.mean(features, axis=0)
            new_cov = np.cov(features, rowvar=False)
            new_count = len(features)
            
            total_count = self.reference_count + new_count
            
            # Update mean
            delta = new_mean - self.reference_mean
            self.reference_mean += delta * new_count / total_count
            
            # Update covariance
            self.reference_cov = (self.reference_count * self.reference_cov + 
                                 new_count * new_cov + 
                                 np.outer(delta, delta) * self.reference_count * new_count / total_count) / total_count
            
            self.reference_count = total_count
    
    def detect_drift(self, new_features: np.ndarray) -> Tuple[bool, float]:
        """
        Detect feature drift in new features
        
        :param new_features: New feature vectors to check for drift
        :return: Tuple of (drift_detected, drift_score)
        """
        if self.reference_mean is None or self.reference_cov is None:
            return False, 0.0
        
        new_mean = np.mean(new_features, axis=0)
        new_cov = np.cov(new_features, rowvar=False)
        
        # Calculate Mahalanobis distance between distributions
        try:
            cov_inv = np.linalg.inv(self.reference_cov)
            mean_diff = new_mean - self.reference_mean
            mahalanobis_dist = np.sqrt(np.dot(np.dot(mean_diff.T, cov_inv), mean_diff))
        except np.linalg.LinAlgError:
            # Singular matrix, use Euclidean distance
            mahalanobis_dist = np.linalg.norm(new_mean - self.reference_mean)
        
        drift_detected = mahalanobis_dist > self.threshold
        return drift_detected, mahalanobis_dist


class PerformanceMonitor:
    """
    Monitors retrieval performance
    """
    
    def __init__(self):
        """Initialize the performance monitor"""
        self.query_count = 0
        self.total_response_time = 0.0
        self.avg_precision = 0.0
        self.avg_recall = 0.0
        self.index_size = 0
    
    def record_query(self, response_time: float, precision: float = 0.0, recall: float = 0.0):
        """
        Record a query performance
        
        :param response_time: Query response time in seconds
        :param precision: Query precision
        :param recall: Query recall
        """
        self.query_count += 1
        self.total_response_time += response_time
        self.avg_precision = ((self.avg_precision * (self.query_count - 1)) + precision) / self.query_count
        self.avg_recall = ((self.avg_recall * (self.query_count - 1)) + recall) / self.query_count
    
    def update_index_size(self, size: int):
        """
        Update the index size
        
        :param size: New index size
        """
        self.index_size = size
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get performance statistics
        
        :return: Dictionary of performance metrics
        """
        return {
            'query_count': self.query_count,
            'avg_response_time': self.total_response_time / self.query_count if self.query_count > 0 else 0.0,
            'avg_precision': self.avg_precision,
            'avg_recall': self.avg_recall,
            'index_size': self.index_size
        }
    
    def reset(self):
        """
        Reset performance statistics
        """
        self.query_count = 0
        self.total_response_time = 0.0
        self.avg_precision = 0.0
        self.avg_recall = 0.0


class RetrievalEngine:
    """
    Main retrieval engine that coordinates all components
    """
    
    def __init__(self):
        """Initialize the retrieval engine"""
        self.extractor = FeatureExtractor()
        self.learner = IncrementalLearner()
        self.index_manager = IndexManager()
        self.drift_detector = DriftDetector()
        self.performance_monitor = PerformanceMonitor()
        self.image_features: Dict[str, ImageFeature] = {}  # image_id -> ImageFeature
    
    def build_index(self, image_paths: List[str]):
        """
        Build the initial index from a list of image paths
        
        :param image_paths: List of image file paths
        """
        # Extract features for all images
        features = []
        for path in image_paths:
            try:
                feat = self.extractor.extract_features(path)
                features.append(feat)
                self.image_features[feat.image_id] = feat
            except Exception as e:
                print(f"Error extracting features from {path}: {e}")
        
        # Build inverted index
        self.index_manager.build_inverted_index(features)
        
        # Initial fit for incremental learner
        cnn_embeddings = [feat.cnn_embedding for feat in features if feat.cnn_embedding is not None]
        if cnn_embeddings:
            self.learner.fit_initial(cnn_embeddings)
            self.drift_detector.update_reference(np.array(cnn_embeddings))
        
        # Update performance monitor
        self.performance_monitor.update_index_size(len(features))
    
    def add_images(self, image_paths: List[str]) -> Tuple[bool, float]:
        """
        Add new images to the index incrementally
        
        :param image_paths: List of image file paths to add
        :return: Tuple of (drift_detected, drift_score)
        """
        # Extract features
        new_features = []
        for path in image_paths:
            try:
                feat = self.extractor.extract_features(path)
                new_features.append(feat)
                self.image_features[feat.image_id] = feat
            except Exception as e:
                print(f"Error extracting features from {path}: {e}")
        
        if not new_features:
            return False, 0.0
        
        # Update index
        self.index_manager.update_index(new_features)
        
        # Incremental learning
        cnn_embeddings = [feat.cnn_embedding for feat in new_features if feat.cnn_embedding is not None]
        drift_detected = False
        drift_score = 0.0
        
        if cnn_embeddings:
            # Detect drift
            drift_detected, drift_score = self.drift_detector.detect_drift(np.array(cnn_embeddings))
            
            # Update learner
            self.learner.partial_fit(cnn_embeddings)
            
            # Update reference distribution if no drift or drift is acceptable
            if not drift_detected:
                self.drift_detector.update_reference(np.array(cnn_embeddings))
        
        # Update performance monitor
        self.performance_monitor.update_index_size(len(self.image_features))
        
        return drift_detected, drift_score
    
    def retrieve(self, query: Dict[str, Any], top_k: int = 10) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Retrieve images based on query conditions
        
        :param query: Query dictionary with conditions
        :param top_k: Number of top results to return
        :return: List of tuples (image_id, similarity_score, metadata)
        """
        import time
        start_time = time.time()
        
        # Parse query terms
        query_terms = []
        
        # Color-related terms
        if 'color' in query:
            # Simplified color query handling
            query_terms.append(f"color_{query['color']}")
        
        # Metadata terms
        if 'year' in query:
            query_terms.append(f"exif_year_{query['year']}")
        
        if 'camera_model' in query:
            query_terms.append(f"exif_camera_{query['camera_model']}")
        
        # Textual query
        if 'text' in query:
            query_terms.append(query['text'].lower())
        
        # Query inverted index
        candidate_ids = self.index_manager.query_inverted_index(query_terms)
        
        # If no candidates from inverted index, use all images
        if not candidate_ids:
            candidate_ids = set(self.image_features.keys())
        
        # Get feature vectors for candidates
        candidate_features = self.index_manager.get_feature_vectors(candidate_ids)
        
        if not candidate_features:
            return []
        
        # If query has an image, use it for similarity comparison
        if 'image' in query:
            # Extract features from query image
            query_image = query['image']
            query_feat = self.extractor.extract_features(query_image)
            query_vec = query_feat.cnn_embedding or query_feat.color_histogram
            
            # Calculate similarities
            similarities = []
            for img_id, vec in candidate_features.items():
                sim = cosine_similarity([query_vec], [vec])[0][0]
                similarities.append((img_id, sim))
        else:
            # Simple random ranking for demonstration
            similarities = [(img_id, np.random.rand()) for img_id in candidate_ids]
        
        # Sort by similarity descending
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Get top K results
        top_results = similarities[:top_k]
        
        # Prepare final results
        results = []
        for img_id, score in top_results:
            if img_id in self.image_features:
                metadata = self.image_features[img_id].metadata
                results.append((img_id, score, metadata))
        
        # Record performance
        response_time = time.time() - start_time
        self.performance_monitor.record_query(response_time)
        
        return results
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """
        Get performance statistics
        
        :return: Dictionary of performance metrics
        """
        return self.performance_monitor.get_stats()
    
    def save_state(self, state_path: str):
        """
        Save the engine state to disk
        
        :param state_path: Path to save the state
        """
        # Save index
        index_path = os.path.join(state_path, 'index.json')
        self.index_manager.save_index(index_path)
        
        # Save learner state (simplified)
        learner_state = {
            'n_components': self.learner.n_components,
            'is_fitted': self.learner.is_fitted
        }
        learner_path = os.path.join(state_path, 'learner.json')
        with open(learner_path, 'w') as f:
            json.dump(learner_state, f, indent=2)
    
    def load_state(self, state_path: str):
        """
        Load the engine state from disk
        
        :param state_path: Path to load the state from
        """
        # Load index
        index_path = os.path.join(state_path, 'index.json')
        if os.path.exists(index_path):
            self.index_manager.load_index(index_path)


def create_retrieval_engine() -> RetrievalEngine:
    """
    Create a new retrieval engine instance
    
    :return: New retrieval engine
    """
    return RetrievalEngine()
