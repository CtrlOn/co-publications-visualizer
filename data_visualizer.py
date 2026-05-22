import json
import os
import shutil
from typing import List, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import smacof
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go

from config import CACHE_DIR, OUTPUT_DIR, MATRIX_CACHE_FILE, EMPLOYEE_CACHE_FILE, PCA_PLOT_FILE, SMACOF_PLOT_FILE


def _print_status_line(message: str) -> None:
    width = shutil.get_terminal_size(fallback=(80, 20)).columns
    print(f"\r{message.ljust(width)}", end="", flush=True)


def load_matrix() -> Tuple[List[str], List[str], np.ndarray]:
    print("Kraunama matrica ir darbuotoju duomenys...", flush=True)
    employee_cache_file = os.path.join(CACHE_DIR, EMPLOYEE_CACHE_FILE)
    matrix_cache_file = os.path.join(CACHE_DIR, MATRIX_CACHE_FILE)

    if not os.path.exists(employee_cache_file) or not os.path.exists(matrix_cache_file):
        raise FileNotFoundError("Cache files not found. Run data_collector first.")

    with open(employee_cache_file, "r", encoding="utf-8") as f:
        employees = json.load(f)

    with np.load(matrix_cache_file) as data:
        matrix_array = data["matrix"]

    names = [e["name"] for e in employees]
    groups = [e.get("group", "Unknown") for e in employees]
    return names, groups, matrix_array


def counts_to_dissimilarity(matrix: np.ndarray) -> np.ndarray:
    ## SVARBI DALIS:
    # Kadangi turimi duomenys yra "kontrastingi" t.y. darbuotojai arba visai neturi ryšių, arba jei turi, tai dažnai daug
    # Dėl to bendrų publikacijų kiekį transformuojame exponentiškai.
    # Naudojant sqrt kai kurie taškeliai overlap'ina, o cbrt (cube root) atrodo geriau
    # Ateityje pridėsiu paleidimo argumentą, su formulių šablonais, jei programa būtų naudojama kitiems duomenims
    D = 1.0 / (np.cbrt(matrix) + 1.0)
    np.fill_diagonal(D, 0.0)
    return D


def embedding_pca(dissim: np.ndarray, n_components: int = 2) -> np.ndarray:
    print("Skaiciuojamas PCA...", flush=True)
    scaled = StandardScaler().fit_transform(dissim)
    pca = PCA(n_components=n_components, svd_solver="full", random_state=0)
    return pca.fit_transform(scaled)


def embedding_smacof(dissim: np.ndarray, attempts: int = 1, init_coords: np.ndarray = None, n_components: int = 2) -> np.ndarray:
    if attempts < 1:
        raise ValueError("attempts must be >= 1")

    print(f"Skaiciuojamas SMACOF...", flush=True)

    # Jei pass'intas argumentas "attempts=pca", grafas deterministiskas, uztenka vieno bandymo
    if init_coords is not None:
        coords, _stress = smacof(
            dissimilarities=dissim,
            metric=True,
            n_components=n_components,
            init=init_coords,
            n_init=1,
            n_jobs=None,
            max_iter=3000,
            verbose=0,
            eps=1e-9,
            random_state=0,
        )
        return coords

    # Jei pass'intas argumentas "attempts=<sveikas_skaicius>", tai atliekam skaičiavimus tiek kartų ir parenkam geriausia"
    best_coords = None
    best_stress = float("inf")

    for seed in range(attempts):
        coords, stress = smacof(
            dissimilarities=dissim,
            metric=True,
            n_components=n_components,
            init=None,
            n_init=1,
            n_jobs=None,
            max_iter=3000,
            verbose=0,
            eps=1e-9,
            random_state=seed,
        )
        if stress < best_stress:
            best_stress = stress
            best_coords = coords
        _print_status_line(f"  bandymas {seed + 1}/{attempts}, best_stress: {best_stress:.4f}, stress: {stress:.4f}")

    print()
    return best_coords


def _initials(full_name: str) -> str:
    parts = [p for p in full_name.replace('-', ' ').split() if p]
    if len(parts) >= 2:
        first = parts[0][0].upper()
        last = parts[-1][0].upper()
        return f"{last}{first}"
    # Jei darbuotojas turi tik viena vardą, naudojama viena raidė
    if parts:
        return parts[0][0].upper()
    return ""


def plot_embedding(names: List[str], groups: List[str], coords: np.ndarray, out_path: str, matrix: np.ndarray = None, links: bool = False) -> None:
    print(f"Braizomas grafikas: {os.path.basename(out_path)}", flush=True)
    fig, ax = plt.subplots(figsize=(10, 10))
    x, y = coords[:, 0], coords[:, 1]

    ax.set_box_aspect(1)
    # Kai yra "links" grid'o nededam, nes bus per daug mišrainės.
    if not links:
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)

    unique_groups = sorted(set(groups))
    cmap = plt.get_cmap("tab10")
    color_map = {g: cmap(i % cmap.N) for i, g in enumerate(unique_groups)}
    colors = [color_map[g] for g in groups]

    # Jei duotas "links" argumentas - nubraizome ryšius tarp taškų pagal bendrų publikacijų skaičių.
    if links and matrix is not None:
        try:
            max_count = float(matrix.max())
        except Exception:
            max_count = 0.0

        if max_count > 0:
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    cnt = matrix[i, j]
                    if cnt <= 0:
                        continue
                    norm = float(cnt) / max_count
                    # Linijos storis ir skaidrumas priklauso nuo bendrų darbų kiekio
                    lw = 0.3 + 1.7 * norm
                    alpha = 0.15 + 0.8 * norm
                    ax.plot([x[i], x[j]], [y[i], y[j]], color="gray", linewidth=lw, alpha=alpha, zorder=1)

    ax.scatter(x, y, s=40, alpha=0.95, c=colors, zorder=2)

    for i, name in enumerate(names):
        label = _initials(name)
        ax.text(x[i], y[i], label, fontsize=6.5, ha="right", va="bottom", zorder=3) # dešinysis lygiavimas

    # Legendos taškeliai padirbti su nulinio ilgio linija, kad atrodytu kaip scatter'yje
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=7, markerfacecolor=color_map[g], markeredgecolor=color_map[g], label=g)
        for g in unique_groups
    ]
    ax.legend(handles=handles, title="Grupės", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, borderaxespad=0.0)

    ax.set_title("DMSTI darbuotojai plokštumoje pagal bendrų publikacijų kiekį")
    fig.subplots_adjust(left=0.08, right=0.78, top=0.92, bottom=0.08)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_embedding_html(names: List[str], groups: List[str], coords: np.ndarray, out_path: str, matrix: np.ndarray = None, links: bool = False) -> None:
    print(f"Braizomas 3D HTML grafikas: {os.path.basename(out_path)}", flush=True)
    unique_groups = sorted(set(groups))
    cmap = plt.get_cmap("tab10")
    color_map = {g: cmap(i % cmap.N) for i, g in enumerate(unique_groups)}

    data = []
    coords = np.asarray(coords)
    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]

    # Išdėstome taškus pagal grupes, kad tos pačios grupės būtų vienoje "trace" ir galėtume joms priskirti bendrą legendą
    for g in unique_groups:
        indices = [i for i, gg in enumerate(groups) if gg == g]
        if not indices:
            continue
        trace = go.Scatter3d(
            x=xs[indices].tolist(),
            y=ys[indices].tolist(),
            z=zs[indices].tolist(),
            mode="markers+text",
            marker=dict(size=4, color=["rgba(%d,%d,%d,1)" % tuple(int(255 * c) for c in color_map[g][:3]) for _ in indices]),
            text=[_initials(names[i]) for i in indices],
            textposition="top center",
            name=g,
        )
        data.append(trace)

    # links kaip Scatter3d.lines
    if links and matrix is not None:
        try:
            max_count = float(matrix.max())
        except Exception:
            max_count = 0.0

        if max_count > 0:
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    cnt = matrix[i, j]
                    if cnt <= 0:
                        continue
                    norm = float(cnt) / max_count
                    lw = 0.5 + 4.0 * norm
                    line = go.Scatter3d(
                        x=[xs[i], xs[j]],
                        y=[ys[i], ys[j]],
                        z=[zs[i], zs[j]],
                        mode="lines",
                        line=dict(color="gray", width=lw),
                        opacity=0.5,
                        showlegend=False,
                    )
                    data.append(line)

    layout = go.Layout(
        scene=dict(
            xaxis=dict(title="X"),
            yaxis=dict(title="Y"),
            zaxis=dict(title="Z"),
        ),
        margin=dict(l=0, r=0, b=0, t=30),
        legend=dict(itemsizing="constant"),
    )

    fig = go.Figure(data=data, layout=layout)
    fig.update_layout(title_text="DMSTI darbuotojai 3D")
    # pilnai "standalone" html failas, veikiantis tiesiog paleistas per browserį
    fig.write_html(out_path, include_plotlyjs=True, full_html=True)


def main(attempts: Union[int, str] = 1, links: bool = False, render_3d: bool = False):

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names, groups, mat = load_matrix()
    if mat.size == 0: 
        raise SystemExit("Empty matrix")

    dissim = counts_to_dissimilarity(mat)

    if render_3d:
        pca_coords_3d = embedding_pca(dissim, n_components=3)
        if isinstance(attempts, str) and attempts.lower() == "pca":
            smacof_coords_3d = embedding_smacof(dissim, attempts=1, init_coords=pca_coords_3d, n_components=3)
        else:
            smacof_coords_3d = embedding_smacof(dissim, attempts=attempts, init_coords=None, n_components=3)

        # "-3d" failo gale
        pca_base, _ = os.path.splitext(PCA_PLOT_FILE)
        smacof_base, _ = os.path.splitext(SMACOF_PLOT_FILE)
        pca_html = f"{pca_base}-3d.html"
        smacof_html = f"{smacof_base}-3d.html"

        plot_embedding_html(names, groups, pca_coords_3d, os.path.join(OUTPUT_DIR, pca_html), matrix=mat, links=links)
        plot_embedding_html(names, groups, smacof_coords_3d, os.path.join(OUTPUT_DIR, smacof_html), matrix=mat, links=links)
    else:
        pca_coords = embedding_pca(dissim)
        if isinstance(attempts, str) and attempts.lower() == "pca":
            smacof_coords = embedding_smacof(dissim, attempts=1, init_coords=pca_coords)
        else:
            smacof_coords = embedding_smacof(dissim, attempts=attempts, init_coords=None)

        plot_embedding(names, groups, pca_coords, os.path.join(OUTPUT_DIR, PCA_PLOT_FILE), matrix=mat, links=links)
        plot_embedding(names, groups, smacof_coords, os.path.join(OUTPUT_DIR, SMACOF_PLOT_FILE), matrix=mat, links=links)

    print("Vizualizavimas baigtas.", flush=True)


if __name__ == "__main__":
    main()
