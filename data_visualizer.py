import json
import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler

from config import OUTPUT_DIR, MATRIX_CACHE_FILE, EMPLOYEE_CACHE_FILE


def _ensure_output():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_matrix() -> tuple[List[str], np.ndarray]:
    if not os.path.exists(EMPLOYEE_CACHE_FILE) or not os.path.exists(MATRIX_CACHE_FILE):
        raise FileNotFoundError("Cache files not found. Run data_collector first.")
    
    with open(EMPLOYEE_CACHE_FILE, "r", encoding="utf-8") as f:
        employees = json.load(f)
    
    data = np.load(MATRIX_CACHE_FILE)
    matrix_array = data["matrix"]
    
    names = [e["name"] for e in employees]
    return names, matrix_array


def counts_to_dissimilarity(matrix: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        D = 1.0 / (matrix + 1.0)
    np.fill_diagonal(D, 0.0)
    return D


def embedding_pca(dissim: np.ndarray, n_components: int = 2) -> np.ndarray:
    scaled = StandardScaler().fit_transform(dissim)
    pca = PCA(n_components=n_components, svd_solver="full", random_state=0)
    return pca.fit_transform(scaled)


def embedding_smacof(dissim: np.ndarray, n_components: int = 2, random_state: int = 0) -> np.ndarray:
    mds = MDS(
        n_components=n_components,
        metric_mds=True,
        metric="precomputed",
        init="classical_mds",
        n_init=1,
        max_iter=3000,
        eps=1e-9,
        random_state=random_state,
    )
    coords = mds.fit_transform(dissim)
    return coords


def plot_embedding(names: List[str], coords: np.ndarray, out_path: str, title: str) -> None:
    plt.figure(figsize=(10, 8))
    x, y = coords[:, 0], coords[:, 1]
    plt.scatter(x, y, s=40, alpha=0.8)
    for i, name in enumerate(names):
        plt.text(x[i] + 0.01, y[i] + 0.01, name, fontsize=8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    _ensure_output()
    names, mat = load_matrix()
    if mat.size == 0:
        raise SystemExit("Empty matrix")

    dissim = counts_to_dissimilarity(mat)

    pca_coords = embedding_pca(dissim)
    smacof_coords = embedding_smacof(dissim)

    plot_embedding(names, pca_coords, os.path.join(OUTPUT_DIR, "embedding_pca.png"), "PCA embedding (standardized dissimilarity profiles)")
    plot_embedding(names, smacof_coords, os.path.join(OUTPUT_DIR, "embedding_smacof.png"), "SMACOF MDS embedding")

    print("Saved: output/embedding_pca.png, output/embedding_smacof.png")


if __name__ == "__main__":
    main()
