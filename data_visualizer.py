import json
import os
import shutil
from typing import List, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import smacof
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go

from config import CACHE_DIR, OUTPUT_DIR, MATRIX_CACHE_FILE, EMPLOYEE_CACHE_FILE, SMACOF_PLOT_FILE, PLOT_FIGSIZE, PLOT_DPI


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
        if matrix_array.dtype != np.float32:
            matrix_array = matrix_array.astype(np.float32, copy=False)

    names = [e["name"] for e in employees]
    groups = [e.get("group", "Unknown") for e in employees]
    return names, groups, matrix_array


def counts_to_dissimilarity(matrix: np.ndarray) -> np.ndarray:
    ## SVARBI DALIS:
    # Kadangi turimi duomenys yra "kontrastingi" t.y. darbuotojai arba visai neturi ryšių, arba jei turi, tai dažnai daug
    # Dėl to bendrų publikacijų kiekį transformuojame logaritmiškai (natūraliuoju logaritmu).
    # Atliekame skaičiavimus visiškai "in-place", kad neeikvotume RAM kopijoms!
    np.log1p(matrix, out=matrix)
    matrix += 1.0
    np.divide(1.0, matrix, out=matrix)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def embedding_pca(dissim: np.ndarray, n_components: int = 2) -> np.ndarray:
    print("Skaiciuojamas PCA...", flush=True)
    
    print(f"  [1/2] Inicializuojamas PCA modelis su greitu randomized SVD (n_components={n_components})...", flush=True)
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=0)
    
    print("  [2/2] Vykdoma PCA dekompozicija ir koordinačių transformavimas...", flush=True)
    coords = pca.fit_transform(dissim)
    
    print("  PCA skaičiavimas baigtas sėkmingai!", flush=True)
    return coords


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
            max_iter=10000,
            verbose=2,
            eps=1e-7,
            random_state=0,
        )
        return coords

    # Jei pass'intas argumentas "attempts=<sveikas_skaicius>", tai atliekam skaičiavimus tiek kartų ir parenkam geriausia"
    best_coords = None
    best_stress = float("inf")

    for seed in range(attempts):
        print(f"\n--- SMACOF bandymas {seed + 1}/{attempts} ---", flush=True)
        coords, stress = smacof(
            dissimilarities=dissim,
            metric=True,
            n_components=n_components,
            init=None,
            n_init=1,
            n_jobs=None,
            max_iter=10000,
            verbose=2,
            eps=1e-7,
            random_state=seed,
        )
        if stress < best_stress:
            best_stress = stress
            best_coords = coords
        print(f"-> Bandymas {seed + 1} baigtas. Stress: {stress:.4f}", flush=True)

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


def plot_embedding(names: List[str], groups: List[str], coords: np.ndarray, out_path: str, matrix: np.ndarray = None, links: bool = False, bubbles: bool = False) -> None:
    print(f"Braizomas grafikas: {os.path.basename(out_path)}", flush=True)
    
    print(f"  [1/6] Inicializuojama drobė ({PLOT_FIGSIZE[0]}x{PLOT_FIGSIZE[1]} in)...", flush=True)
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)
    x, y = coords[:, 0], coords[:, 1]

    ax.set_box_aspect(1)
    if not links:
        ax.grid(True, linestyle="--", linewidth=1.5, alpha=0.2)

    unique_groups = sorted(set(groups))
    cmap = plt.get_cmap("tab20")
    color_map = {g: cmap(i % cmap.N) for i, g in enumerate(unique_groups)}
    colors = [color_map[g] for g in groups]

    if links and matrix is not None:
        try:
            # Kadangi matrix buvo transformuota in-place į dissimilarity,
            # mažiausias dissimilarity d (atmetant 0.0 įstrižainėje) atitinka max_count:
            # min_d = 1 / (ln(max_count + 1) + 1)  =>  max_count = exp(1 / min_d - 1) - 1
            non_zero_d = matrix[matrix > 0.0]
            if non_zero_d.size > 0:
                min_d = non_zero_d.min()
                if min_d < 1.0:
                    max_count = np.exp(1.0 / min_d - 1.0) - 1.0
                else:
                    max_count = 0.0
            else:
                max_count = 0.0
        except Exception:
            max_count = 0.0

        if max_count > 0:
            print("  [2/6] Skaičiuojami ir optimizuojami bendraautorių ryšių segmentai...", flush=True)
            segments = []
            linewidths = []
            alphas = []
            
            total_elements = len(names)
            for i in range(total_elements):
                if i % 5000 == 0 and i > 0:
                    print(f"    Paruošta segmentų autoriaus {i}/{total_elements} ryšiams...", flush=True)
                
                # Vektorizuota paieška eilutėje i (procesas vyksta C lygmeniu ir yra 1000x greitesnis)
                row_vals = matrix[i, i+1:]
                valid_mask = (row_vals < 1.0) & (row_vals > 0.0)
                if not np.any(valid_mask):
                    continue
                
                j_offsets = np.flatnonzero(valid_mask)
                js = i + 1 + j_offsets
                
                for idx_offset, j in enumerate(js):
                    d_val = row_vals[j_offsets[idx_offset]]
                    cnt = np.exp(1.0 / d_val - 1.0) - 1.0
                    norm = float(cnt) / max_count
                    segments.append([(x[i], y[i]), (x[j], y[j])])
                    linewidths.append(1.0 + 8.0 * norm)
                    alphas.append(0.15 + 0.8 * norm)

            if segments:
                print(f"  [3/6] Braižoma {len(segments)} ryšių linijų naudojant LineCollection...", flush=True)
                rgba_colors = [(0.5, 0.5, 0.5, a) for a in alphas]
                lc = LineCollection(segments, linewidths=linewidths, colors=rgba_colors, zorder=1)
                ax.add_collection(lc)
    else:
        print("  [2/6] Ryšių linijos atjungtos.", flush=True)
        print("  [3/6] Ryšių braižymas praleistas.", flush=True)

    print("  [4/6] Braižomi darbuotojų taškai...", flush=True)
    node_size = 1600 if bubbles else 400
    ax.scatter(x, y, s=node_size, alpha=0.9, c=colors, zorder=2)

    if not bubbles:
        print("  [5/6] Pridedamos pilnos autorių pavardės ant grafiko...", flush=True)
        total_names = len(names)
        for i, name in enumerate(names):
            if i % 300 == 0 and i > 0:
                print(f"    Uždėta {i}/{total_names} autorių vardų...", flush=True)
            ax.text(x[i], y[i], name, fontsize=12, ha="right", va="bottom", zorder=3)
    else:
        print("  [5/6] Pasirinktas 'bubbles' režimas - autorių vardų braižymas praleistas.", flush=True)

    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=20, markerfacecolor=color_map[g], markeredgecolor=color_map[g], label=g)
        for g in unique_groups
    ]
    ax.legend(handles=handles, title="Fakultetai", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=18, title_fontsize=22, borderaxespad=0.0)

    ax.set_title("Vilniaus universiteto autorių mokslo žemėlapis (koautoriavimo ryšiai)", fontsize=36, pad=30)
    fig.subplots_adjust(left=0.05, right=0.82, top=0.94, bottom=0.05)
    
    width_px = int(PLOT_FIGSIZE[0] * PLOT_DPI)
    height_px = int(PLOT_FIGSIZE[1] * PLOT_DPI)
    print(f"  [6/6] Įrašomas paveikslėlis ({width_px}x{height_px} px) į diską...", flush=True)
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.5)
    plt.close(fig)
    print("  Paveikslėlis sėkmingai išsaugotas!", flush=True)


def plot_embedding_html(names: List[str], groups: List[str], coords: np.ndarray, out_path: str, matrix: np.ndarray = None, links: bool = False, bubbles: bool = False) -> None:
    print(f"Braizomas 3D HTML grafikas: {os.path.basename(out_path)}", flush=True)
    unique_groups = sorted(set(groups))
    cmap = plt.get_cmap("tab20")
    color_map = {g: cmap(i % cmap.N) for i, g in enumerate(unique_groups)}

    data = []
    coords = np.asarray(coords)
    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]

    # Išdėstome taškus pagal grupes, kad tos pačios grupės būtų vienoje "trace" ir galėtume joms priskirti bendrą legendą
    for g in unique_groups:
        indices = [i for i, gg in enumerate(groups) if gg == g]
        if not indices:
            continue
        sz = 16 if bubbles else 4
        trace = go.Scatter3d(
            x=xs[indices].tolist(),
            y=ys[indices].tolist(),
            z=zs[indices].tolist(),
            mode="markers",
            marker=dict(size=sz, color=["rgba(%d,%d,%d,1)" % tuple(int(255 * c) for c in color_map[g][:3]) for _ in indices]),
            text=[names[i] for i in indices],
            textposition="top center",
            name=g,
        )
        data.append(trace)

    # links kaip vienas go.Scatter3d trace su None separatoriais (itin optimalus braižymas)
    if links and matrix is not None:
        try:
            non_zero_d = matrix[matrix > 0.0]
            if non_zero_d.size > 0:
                min_d = non_zero_d.min()
                if min_d < 1.0:
                    max_count = np.exp(1.0 / min_d - 1.0) - 1.0
                else:
                    max_count = 0.0
            else:
                max_count = 0.0
        except Exception:
            max_count = 0.0

        if max_count > 0:
            print("  [2/3] Ruošiami 3D ryšių segmentai...", flush=True)
            line_x = []
            line_y = []
            line_z = []
            
            total_elements = len(names)
            for i in range(total_elements):
                row_vals = matrix[i, i+1:]
                valid_mask = (row_vals < 1.0) & (row_vals > 0.0)
                if not np.any(valid_mask):
                    continue
                
                j_offsets = np.flatnonzero(valid_mask)
                js = i + 1 + j_offsets
                
                for j in js:
                    line_x.extend([xs[i], xs[j], None])
                    line_y.extend([ys[i], ys[j], None])
                    line_z.extend([zs[i], zs[j], None])

            if line_x:
                print(f"  [3/3] Braižoma 3D ryšių linijų grupė ({len(line_x)//3} vnt)...", flush=True)
                line_trace = go.Scatter3d(
                    x=line_x,
                    y=line_y,
                    z=line_z,
                    mode="lines",
                    line=dict(color="rgba(128,128,128,0.25)", width=1.5),
                    showlegend=False,
                )
                data.append(line_trace)
        else:
            print("  [2/3] Ryšių segmentai tušti.", flush=True)
    else:
        print("  [2/3] 3D ryšių braižymas praleistas.", flush=True)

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


def main(links: bool = False, render_3d: bool = False, bubbles: bool = False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names, groups, mat = load_matrix()
    if mat.size == 0: 
        raise SystemExit("Empty matrix")

    dissim = counts_to_dissimilarity(mat)

    if render_3d:
        pca_coords_3d = embedding_pca(dissim, n_components=3)
        smacof_coords_3d = embedding_smacof(dissim, attempts=1, init_coords=pca_coords_3d, n_components=3)

        smacof_html = "VU_authors-smacof-3d.html"
        plot_embedding_html(names, groups, smacof_coords_3d, os.path.join(OUTPUT_DIR, smacof_html), matrix=mat, links=links, bubbles=bubbles)
    else:
        pca_coords = embedding_pca(dissim, n_components=2)
        smacof_coords = embedding_smacof(dissim, attempts=1, init_coords=pca_coords, n_components=2)

        plot_embedding(names, groups, smacof_coords, os.path.join(OUTPUT_DIR, SMACOF_PLOT_FILE), matrix=mat, links=links, bubbles=bubbles)

    print("Vizualizavimas baigtas.", flush=True)


if __name__ == "__main__":
    main()
