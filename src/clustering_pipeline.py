"""
Advanced Deep Clustering Pipeline with Autoencoders, Attention Mechanisms, and Contrastive Learning
Main pipeline implementation for unsupervised representation learning and clustering evaluation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                           calinski_harabasz_score, adjusted_rand_score,
                           normalized_mutual_info_score, homogeneity_score)
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import os
import warnings
from datasets import load_dataset
from PIL import Image
import torchvision.transforms as transforms
from typing import Dict, List, Tuple, Optional, Any
import json
import time
from dataclasses import dataclass
from abc import ABC, abstractmethod

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Install required packages if not available
try:
    import umap
except ImportError:
    print("📦 Installing UMAP...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "umap-learn", "-q"])
    import umap

from .models.autoencoder import AdvancedClusteringAutoencoder
from .models.attention import MultiHeadAttention
from .models.variational import VariationalLayer
from .training.trainer import AdvancedTrainingSystem
from .evaluation.evaluator import AdvancedEvaluationSystem
from .evaluation.visualization import AdvancedVisualizationSystem
from .data.preprocessing import AdvancedDataProcessor


@dataclass
class HyperParameters:
    """Advanced hyperparameter configuration"""
    encoder_layers: List[int] = None
    latent_dimensions: int = 64
    dropout_rate: float = 0.2
    batch_normalization: bool = True
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    pretraining_epochs: int = 50
    clustering_epochs: int = 30
    num_clusters: int = 3
    alpha: float = 1.0  # Student t-distribution parameter
    clustering_weight: float = 0.1
    temperature: float = 0.5
    use_attention: bool = True
    use_variational: bool = True
    use_contrastive: bool = True
    use_prototype: bool = True

    def __post_init__(self):
        if self.encoder_layers is None:
            self.encoder_layers = [1024, 512, 256, 128]


def setup_environment(seed: int = 2024) -> torch.device:
    """Enhanced environment setup with better reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initialized environment on {device} with seed {seed}")
    return device


class AdvancedClusteringPipeline:
    """Complete advanced clustering pipeline"""

    def __init__(self, config: HyperParameters):
        self.config = config
        self.device = setup_environment()

        # Initialize components
        self.data_processor = AdvancedDataProcessor(config)
        self.visualization = AdvancedVisualizationSystem()

        # Data and model will be set during execution
        self.model = None
        self.trainer = None
        self.evaluator = None
        self.train_loader = None
        self.test_loader = None

    def load_and_process_data(self, dataset_name="beans", max_samples=2000):
        """Load and process data with advanced preprocessing"""
        print("🔄 Loading and processing data...")

        # Load dataset
        dataset, use_synthetic = self.data_processor.load_dataset(dataset_name, max_samples)

        # Process data
        train_data, train_labels, test_data, test_labels = self.data_processor.process_data(
            dataset, use_synthetic, image_size=64
        )

        print(f"📊 Data loaded: Train {train_data.shape}, Test {test_data.shape}")

        # Create data loaders
        train_dataset = TensorDataset(torch.FloatTensor(train_data),
                                    torch.LongTensor(train_labels))
        test_dataset = TensorDataset(torch.FloatTensor(test_data),
                                   torch.LongTensor(test_labels))

        self.train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        self.test_loader = DataLoader(test_dataset, batch_size=self.config.batch_size, shuffle=False)

        return train_data.shape[1]  # Return input dimension

    def initialize_model(self, input_dim):
        """Initialize the advanced clustering model"""
        print("🏗️  Initializing advanced clustering model...")

        self.model = AdvancedClusteringAutoencoder(input_dim, self.config).to(self.device)
        self.trainer = AdvancedTrainingSystem(self.model, self.config, self.device)
        self.evaluator = AdvancedEvaluationSystem(self.model, self.device)

        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"📈 Model initialized: {total_params:,} total parameters ({trainable_params:,} trainable)")

    def train_model(self):
        """Execute complete training pipeline"""
        print("🚀 Starting advanced training pipeline...")

        start_time = time.time()

        # Phase 1: Pretraining
        self.trainer.pretrain(self.train_loader)

        # Phase 2: Clustering training
        self.trainer.train_clustering(self.train_loader)

        end_time = time.time()
        print(f"⏱️  Training completed in {end_time - start_time:.2f} seconds")

        # Visualize training history
        self.visualization.plot_training_history(self.trainer.history)

    def evaluate_model(self):
        """Comprehensive model evaluation"""
        print("📊 Performing comprehensive evaluation...")

        # Extract features
        train_embeddings, train_labels = self.evaluator.extract_features(self.train_loader)
        test_embeddings, test_labels = self.evaluator.extract_features(self.test_loader)

        # Get predictions
        train_predictions = self.evaluator.get_cluster_predictions(train_embeddings)
        test_predictions = self.evaluator.get_cluster_predictions(test_embeddings)

        # Evaluate clustering quality
        train_metrics = self.evaluator.comprehensive_evaluation(train_embeddings, train_predictions, train_labels)
        test_metrics = self.evaluator.comprehensive_evaluation(test_embeddings, test_predictions, test_labels)

        # Compare with traditional algorithms
        train_comparison = self.evaluator.compare_algorithms(train_embeddings, train_labels, self.config.num_clusters)
        test_comparison = self.evaluator.compare_algorithms(test_embeddings, test_labels, self.config.num_clusters)

        # Print results
        self._print_evaluation_results(train_metrics, test_metrics, train_comparison, test_comparison)

        # Comprehensive Analysis Dashboard
        print("\n🎨 Generating comprehensive analysis dashboard...")
        self.visualization.plot_comprehensive_analysis(train_embeddings, train_predictions, train_labels,
                                                     self.trainer.history, self.model)

        # Individual visualizations
        print("\n🎯 Generating cluster comparison visualizations...")
        self.visualization.plot_cluster_comparison(train_embeddings, train_predictions, train_comparison, train_labels)

        print("\n📊 Generating metrics comparison...")
        self.visualization.plot_metrics_comparison(train_metrics, train_comparison)

        return {
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'train_comparison': train_comparison,
            'test_comparison': test_comparison
        }

    def _print_evaluation_results(self, train_metrics, test_metrics, train_comparison, test_comparison):
        """Print comprehensive evaluation results"""

        print("\n" + "="*80)
        print("🎯 ADVANCED CLUSTERING EVALUATION RESULTS")
        print("="*80)

        # Neural Network Results
        print("\n🧠 NEURAL NETWORK CLUSTERING:")
        print("-" * 40)
        print("TRAINING SET:")
        for metric, value in train_metrics.items():
            print(f"  {metric.replace('_', ' ').title():.<30} {value:.4f}")

        print("\nTEST SET:")
        for metric, value in test_metrics.items():
            print(f"  {metric.replace('_', ' ').title():.<30} {value:.4f}")

        # Comparison with traditional algorithms
        print("\n🔄 ALGORITHM COMPARISON:")
        print("-" * 40)

        for dataset_name, comparison in [("TRAINING", train_comparison), ("TEST", test_comparison)]:
            print(f"\n{dataset_name} SET:")
            for algorithm, results in comparison.items():
                if 'error' in results:
                    print(f"  {algorithm.upper():.<20} {results['error']}")
                else:
                    print(f"  {algorithm.upper()}:")
                    for metric, value in results.items():
                        if metric in train_metrics:
                            print(f"    {metric.replace('_', ' ').title():.<26} {value:.4f}")

        print("\n" + "="*80)

    def run_complete_pipeline(self, dataset_name="beans", max_samples=2000):
        """Execute the complete advanced clustering pipeline"""

        print("🌟 ADVANCED DEEP CLUSTERING FRAMEWORK")
        print("=" * 50)
        print(f"📋 Configuration:")
        print(f"   Dataset: {dataset_name}")
        print(f"   Max Samples: {max_samples}")
        print(f"   Clusters: {self.config.num_clusters}")
        print(f"   Latent Dim: {self.config.latent_dimensions}")
        print(f"   Features: VAE={self.config.use_variational}, "
              f"Attention={self.config.use_attention}, "
              f"Contrastive={self.config.use_contrastive}")
        print("=" * 50)

        try:
            # Step 1: Data loading and processing
            input_dim = self.load_and_process_data(dataset_name, max_samples)

            # Step 2: Model initialization
            self.initialize_model(input_dim)

            # Step 3: Training
            self.train_model()

            # Step 4: Evaluation
            results = self.evaluate_model()

            print("\n✅ ADVANCED CLUSTERING PIPELINE COMPLETED SUCCESSFULLY!")
            return results
        except Exception as e:
            print(f"\n❌ Pipeline failed with error: {str(e)}")
            raise