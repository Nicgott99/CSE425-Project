# Advanced Deep Clustering Pipeline with Autoencoders, Attention Mechanisms, and Contrastive Learning

## Overview

A sophisticated deep clustering pipeline using autoencoders, attention mechanisms, variational components, and contrastive learning for unsupervised representation learning. This project implements state-of-the-art techniques for clustering evaluation with comprehensive comparisons against traditional algorithms and advanced visualizations.

## Features

- **Advanced Autoencoder Architecture**: Multi-layer encoder-decoder with skip connections and batch normalization
- **Attention Mechanisms**: Multi-head self-attention for enhanced feature representation
- **Variational Components**: VAE-style latent space regularization with KL divergence
- **Contrastive Learning**: InfoNCE loss for better representation learning
- **Prototype-based Clustering**: Learnable cluster prototypes with Student-t distribution
- **Comprehensive Evaluation**: Multiple clustering metrics and algorithm comparisons
- **Advanced Visualizations**: t-SNE, UMAP, and custom analysis dashboards

## Architecture

### Model Components

1. **Encoder Network**: Deep neural network with configurable layers
2. **Variational Layer**: Optional VAE bottleneck for regularization
3. **Attention Module**: Multi-head self-attention mechanism
4. **Decoder Network**: Reconstruction network with skip connections
5. **Clustering Layer**: Prototype-based clustering with learnable centers
6. **Contrastive Head**: Projection network for contrastive learning

### Training Pipeline

1. **Phase 1 - Pretraining**: Focus on reconstruction and representation learning
2. **Phase 2 - Clustering**: Joint optimization of clustering and reconstruction

## Installation

### Requirements

```bash
pip install -r requirements.txt
```

### Dependencies

- Python 3.8+
- PyTorch 1.9+
- scikit-learn
- numpy
- matplotlib
- seaborn
- datasets (Hugging Face)
- umap-learn
- Pillow

## Usage

### Basic Usage

```python
from src.clustering_pipeline import AdvancedClusteringPipeline, HyperParameters

# Configure hyperparameters
config = HyperParameters(
    encoder_layers=[2048, 1024, 512, 256],
    latent_dimensions=128,
    num_clusters=3,
    use_attention=True,
    use_variational=True,
    use_contrastive=True
)

# Initialize and run pipeline
pipeline = AdvancedClusteringPipeline(config)
results = pipeline.run_complete_pipeline(dataset_name="beans", max_samples=1500)
```

### Configuration Options

The `HyperParameters` class provides extensive configuration:

- **Architecture**: `encoder_layers`, `latent_dimensions`, `dropout_rate`
- **Training**: `learning_rate`, `batch_size`, `pretraining_epochs`, `clustering_epochs`
- **Features**: `use_attention`, `use_variational`, `use_contrastive`, `use_prototype`
- **Clustering**: `num_clusters`, `alpha`, `clustering_weight`, `temperature`

## Project Structure

```
CSE425-Project/
├── notebooks/
│   └── Advanced_Deep_Clustering_Pipeline.ipynb    # Main implementation notebook
├── src/
│   ├── __init__.py
│   ├── clustering_pipeline.py      # Main pipeline implementation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── autoencoder.py         # Autoencoder architecture
│   │   ├── attention.py           # Attention mechanisms
│   │   └── variational.py         # Variational components
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py             # Training system
│   │   └── losses.py              # Loss functions
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py           # Evaluation metrics
│   │   └── visualization.py       # Visualization tools
│   └── data/
│       ├── __init__.py
│       └── preprocessing.py       # Data processing
├── tests/
│   ├── __init__.py
│   ├── test_models.py
│   ├── test_training.py
│   └── test_evaluation.py
├── examples/
│   ├── basic_usage.py
│   ├── custom_dataset.py
│   └── hyperparameter_tuning.py
├── docs/
│   ├── architecture.md
│   ├── training.md
│   └── evaluation.md
├── requirements.txt
├── setup.py
└── README.md
```

## Evaluation Metrics

### Clustering Quality
- **Silhouette Score**: Measures cluster separation and cohesion
- **Davies-Bouldin Index**: Lower values indicate better clustering
- **Calinski-Harabasz Index**: Higher values indicate better defined clusters

### Ground Truth Comparison
- **Adjusted Rand Index**: Measures similarity to true clustering
- **Normalized Mutual Information**: Information-theoretic clustering similarity
- **Homogeneity Score**: Measures cluster purity

## Algorithm Comparisons

The pipeline includes comprehensive comparisons with traditional clustering algorithms:

- **K-Means**: Classical centroid-based clustering
- **DBSCAN**: Density-based clustering with noise detection
- **Agglomerative Clustering**: Hierarchical clustering approach

## Visualizations

### Comprehensive Analysis Dashboard
- Training loss curves
- Cluster distribution analysis
- Feature space visualizations (t-SNE, UMAP)
- Reconstruction quality assessment

### Cluster Comparison
- Side-by-side algorithm comparisons
- Embedding space visualizations
- Cluster quality metrics comparison

## Results

The pipeline provides detailed evaluation results including:

1. **Training Metrics**: Reconstruction, variational, contrastive, and clustering losses
2. **Clustering Quality**: Multiple unsupervised evaluation metrics
3. **Algorithm Comparison**: Performance against traditional methods
4. **Visualizations**: Comprehensive analysis dashboard

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{advanced_deep_clustering_2024,
  title={Advanced Deep Clustering Pipeline with Autoencoders, Attention Mechanisms, and Contrastive Learning},
  author={CSE425 Project},
  year={2024},
  url={https://github.com/Nicgott99/CSE425-Project}
}
```

## Acknowledgments

- PyTorch team for the deep learning framework
- Hugging Face for the datasets library
- scikit-learn for traditional clustering algorithms
- UMAP developers for dimensionality reduction

## Contact

For questions or collaboration, please open an issue on GitHub.