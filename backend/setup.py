"""Packaging metadata for the Ouroboros scientific runtime.

For a reproducible CUDA installation, prefer requirements/scientific-cu121.txt.
"""

from setuptools import find_packages, setup

setup(
    name="ouroboros",
    version="0.3.0",
    packages=find_packages(),
    python_requires=">=3.9,<3.10",
    install_requires=[
        "six==1.17.0",
        "tqdm==4.67.1",
        "dill==0.3.9",
        "pyarrow==19.0.0",
        "pandas==1.5.3",
        "scipy==1.13.1",
        "matplotlib==3.9.4",
        "numpy==1.23.5",
        "seaborn==0.13.2",
        "selfies==2.2.0",
        "oddt==0.7",
        "scikit-learn==1.6.1",
        "rdkit==2025.9.2",
        "dgllife==0.3.2",
        "torch==2.2.1",
        "torchvision==0.17.1",
        "torchaudio==2.2.1",
    ],
)
