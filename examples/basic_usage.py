"""
Basic Usage Example for Advanced Deep Clustering Pipeline
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from clustering_pipeline import AdvancedClusteringPipeline, HyperParameters


def main():
    """Basic usage example"""
    
    # Configure hyperparameters
    config = HyperParameters(
        encoder_layers=[2048, 1024, 512, 256],
        latent_dimensions=128,
        dropout_rate=0.3,
        batch_normalization=True,
        learning_rate=2e-4,
        weight_decay=1e-4,
        batch_size=32,
        pretraining_epochs=40,
        clustering_epochs=25,
        num_clusters=3,
        alpha=1.5,
        clustering_weight=0.2,
        temperature=0.3,
        use_attention=True,
        use_variational=True,
        use_contrastive=True,
        use_prototype=True
    )
    
    # Initialize and run pipeline
    pipeline = AdvancedClusteringPipeline(config)
    results = pipeline.run_complete_pipeline(dataset_name="beans", max_samples=1500)
    
    print("\n🎉 Pipeline completed successfully!")
    print(f"Train metrics: {results['train_metrics']}")
    print(f"Test metrics: {results['test_metrics']}")


if __name__ == "__main__":
    main()