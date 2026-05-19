import json
import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.preprocessing import StandardScaler

from config import OUTPUT_DIR, MATRIX_CACHE_FILE, CO_MATRIX


def _ensure_output():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_matrix() -> tuple[List[str], np.ndarray]:
    if os.path.exists(MATRIX_CACHE_FILE):
        with open(MATRIX_CACHE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        employees = [e["name"] for e in payload.get("employees", [])]
        matrix = np.array(payload.get("matrix", []), dtype=float)
        return employees, matrix

    # fallback to CSV
    csv_path = os.path.join(OUTPUT_DIR, CO_MATRIX) # FIXME: split to data_processor.py the csv stuffs
    if not os.path.exists(csv_path):
        raise FileNotFoundError("No matrix cache found (json or csv).")

    import csv

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    names = rows[0][1:]
    mat = []
    for row in rows[1:]:
        mat.append([int(x) for x in row[1:]])

    return names, np.array(mat, dtype=float)


def counts_to_dissimilarity(matrix: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        # 1 / (a + 1)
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
