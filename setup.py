"""
Setup configuration for Advanced Deep Clustering Pipeline
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="advanced-deep-clustering",
    version="1.0.0",
    author="CSE425 Project",
    author_email="",
    description="Advanced Deep Clustering Pipeline with Autoencoders, Attention Mechanisms, and Contrastive Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Nicgott99/CSE425-Project",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "isort>=5.0",
        ],
    },
    keywords="deep learning, clustering, autoencoders, attention, contrastive learning, unsupervised learning",
    project_urls={
        "Bug Reports": "https://github.com/Nicgott99/CSE425-Project/issues",
        "Source": "https://github.com/Nicgott99/CSE425-Project",
    },
)