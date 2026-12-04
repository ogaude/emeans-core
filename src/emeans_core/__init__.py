"""Framework-free e-means clustering backend and near-duplicate removal for the emeans-* integrations.

Importing this package never imports faiss, torch or emeans-rocm: the clustering backend
loads on first use.
"""

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
