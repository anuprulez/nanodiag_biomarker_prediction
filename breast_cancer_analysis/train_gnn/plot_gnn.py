from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
import networkx as nx
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize

# Global styling (adjust as you like; calls remain the same)
sns.set_theme(style="whitegrid", context="talk")


def _as_path(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save(fig: plt.Figure, path: Path, dpi: int = 200) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_loss_acc(
    n_epo, tr_loss, val_loss, tr_acc, val_acc, chosen_model, config, te_acc=None
):
    """
    Save loss and accuracy histories using the actual completed epoch count.
    """
    plot_local_path = _as_path(config.p_plot)
    n_edges = config.n_edges
    dpi = config.dpi

    tr_loss = np.asarray(tr_loss)
    val_loss = np.asarray(val_loss)
    val_acc = np.asarray(val_acc)
    tr_acc = np.asarray(tr_acc)
    te_acc = None if te_acc is None else np.asarray(te_acc)

    # Early stopping can finish before config.n_epo (or the supplied limit).
    n_epo = len(tr_loss)
    if any(len(history) != n_epo for history in (val_loss, tr_acc, val_acc)):
        raise ValueError("Training and validation histories must have equal lengths")
    x_val = np.arange(n_epo)

    # --- Training loss
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(x_val, tr_loss, linewidth=2)
    ax.plot(x_val, val_loss, linewidth=2)
    ax.set_ylabel("Loss")
    ax.set_xlabel("Epochs")
    ax.grid(True)
    plt.legend(["Training", "Validation"])
    ax.set_title(f"Model loss over epochs: {chosen_model}")
    _save(
        fig,
        plot_local_path
        / f"Model_loss_{n_edges}_links_{n_epo}_epochs_{chosen_model}.pdf",
        dpi,
    )

    # Validation/Test/Train accuracy
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(x_val, val_acc, linewidth=2, label="Validation")
    ax.plot(x_val, tr_acc, linewidth=2, label="Train")
    if te_acc is not None:
        ax.plot(x_val, te_acc, linewidth=2, label="Test")
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Epochs")
    ax.grid(True)
    ax.legend(loc="best")
    ax.set_title(f"Model accuracy: {chosen_model}")
    _save(
        fig,
        plot_local_path
        / f"Model_accuracy_{n_edges}_links_{n_epo}_epochs_{chosen_model}.pdf",
        dpi,
    )


def plot_confusion_matrix(
    true_labels, predicted_labels, chosen_model, config, classes=None
):
    """
    Confusion matrix
    """
    plot_local_path = _as_path(config.p_plot)
    n_edges = config.n_edges
    n_epo = config.n_epo
    dpi = config.dpi
    normalize = getattr(config, "normalize", None)

    y_true = np.asarray([int(x) for x in true_labels])
    y_pred = np.asarray([int(x) for x in predicted_labels])

    # If user passed an explicit classes list, respect it; otherwise infer from data
    class_ticks = (
        classes if classes is not None else sorted(np.unique(np.r_[y_true, y_pred]))
    )

    cm = confusion_matrix(y_true, y_pred, labels=class_ticks, normalize=normalize)

    fig, ax = plt.subplots(figsize=(8, 6))
    fmt = ".2f" if normalize else "d"
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_ticks,
        yticklabels=class_ticks,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Labels")
    ax.set_ylabel("True Labels")
    title = f"Confusion Matrix: {chosen_model}"
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    ax.grid(False)
    _save(
        fig,
        plot_local_path
        / f"Confusion_matrix_NPPI_{n_edges}_epochs_{n_epo}_{chosen_model}.pdf",
        dpi,
    )


def plot_precision_recall(y_true, y_scores, chosen_model, config):
    """
    Multiclass Precision-recall with per-class & macro AP.
    """
    plot_local_path = _as_path(config.p_plot)
    n_edges = config.n_edges
    n_epo = config.n_epo
    dpi = config.dpi

    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    labels_sorted = np.unique(y_true)
    if y_scores.ndim != 2 or y_scores.shape[1] != len(labels_sorted):
        raise ValueError(
            f"y_scores must be (n_samples, n_classes={len(labels_sorted)}). Got {y_scores.shape}."
        )

    y_true_bin = label_binarize(y_true, classes=labels_sorted)

    precision: Dict[Union[int, str], np.ndarray] = {}
    recall: Dict[Union[int, str], np.ndarray] = {}
    avg_precision: Dict[Union[int, str], float] = {}

    # per-class
    for i, lab in enumerate(labels_sorted):
        p, r, _ = precision_recall_curve(y_true_bin[:, i], y_scores[:, i])
        precision[str(lab)], recall[str(lab)] = p, r
        avg_precision[str(lab)] = average_precision_score(
            y_true_bin[:, i], y_scores[:, i]
        )

    # micro
    p_micro, r_micro, _ = precision_recall_curve(y_true_bin.ravel(), y_scores.ravel())
    precision["macro"], recall["macro"] = p_micro, r_micro
    avg_precision["macro"] = average_precision_score(
        y_true_bin, y_scores, average="macro"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    for k in [str(l) for l in labels_sorted]:
        ax.plot(
            recall[k],
            precision[k],
            linewidth=2,
            label=f"Class {k} (AP = {avg_precision[k]:.2f})",
        )
    ax.plot(
        recall["macro"],
        precision["macro"],
        linestyle="--",
        linewidth=2,
        label=f"Macro-average (AP = {avg_precision['macro']:.2f})",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Multiclass Precision–Recall Curve: {chosen_model}")
    ax.legend(loc="best")
    ax.grid(True)
    _save(
        fig,
        plot_local_path
        / f"Precision_recall_{n_edges}_N_Epochs_{n_epo}_{chosen_model}.pdf",
        dpi,
    )


def plot_features(features, labels, chosen_model, config, title, flag):
    """
    UMAP visualization of feature vectors.
    """
    plot_local_path = _as_path(config.p_plot)
    n_neighbors = config.umap_n_neighbors
    min_dist = config.umap_min_dist
    metric = config.umap_metric
    umap_random_state = config.SEED
    dpi = config.dpi

    labels = [int(item) for item in labels]
    import umap
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=umap_random_state,
    )
    embeddings = reducer.fit_transform(np.asarray(features))
    df = pd.DataFrame(
        {"UMAP1": embeddings[:, 0], "UMAP2": embeddings[:, 1], "Label": labels}
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        x="UMAP1",
        y="UMAP2",
        hue="Label",
        data=df,
        s=50,
        alpha=0.9,
        ax=ax,
        palette=config.color_palette,
    )
    ax.set_title(title)
    ax.legend(title="Label", loc="best", frameon=True)
    _save(
        fig,
        plot_local_path / f"UMAP_nedbit_dnam_features_{flag}_{chosen_model}.pdf",
        dpi,
    )


def plot_node_embed(features, labels, pred_labels, chosen_model, config, feature_type):
    """
    UMAP of node embeddings
    """
    plot_local_path = _as_path(config.p_plot)
    n_neighbors = config.umap_n_neighbors
    min_dist = config.umap_min_dist
    metric = config.umap_metric
    umap_random_state = config.SEED
    dpi = config.dpi

    labels = [int(item) for item in labels]

    import umap
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=umap_random_state,
    )
    embeddings = reducer.fit_transform(np.asarray(features))
    df = pd.DataFrame(
        {"UMAP1": embeddings[:, 0], "UMAP2": embeddings[:, 1], "Label": labels}
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        x="UMAP1",
        y="UMAP2",
        hue="Label",
        data=df,
        s=50,
        alpha=1.0,
        ax=ax,
        palette=config.color_palette,
    )
    ax.set_title(f"Embeddings UMAP of last GNN layer: {chosen_model}")
    ax.legend(title="Class", loc="best", frameon=True)
    _save(
        fig,
        plot_local_path
        / f"UMAP_node_embeddings_{n_neighbors}_{min_dist}_{feature_type}_{chosen_model}.pdf",
        dpi,
    )


def plot_feature_importance(data, node_mask, mean_mask, xai_node, chosen_model, config):
    plot_local_path = _as_path(config.p_plot)
    n_edges = config.n_edges
    n_epo = config.n_epo
    dpi = config.dpi
    num_features = data.num_node_features
    # Assign groups
    n_nedbit_features = len(config.keep_feature_names.split(","))
    n_bc_features = int(config.get("n_bc_samples", 50))
    n_normal_features = int(config.get("n_normal_samples", 30))
    if num_features != n_nedbit_features + n_bc_features + n_normal_features:
        raise ValueError("Feature count differs from configured NeDBIT and cohort sample counts")
    group_ids = np.zeros(num_features, dtype=int)
    group_ids[:n_nedbit_features] = 0  # Group of nedbit features
    group_ids[n_nedbit_features : n_nedbit_features + n_bc_features] = (
        1  # Group of breast cancer patients
    )
    group_ids[n_nedbit_features + n_bc_features :] = 2  # Group of normal patients
    group_names = ["NeDBIT", "Breast cancer", "Healthy controls"]
    # Collect distributions per group
    distributions = []
    labels = []
    means = []
    for g in range(3):
        idx = np.where(group_ids == g)[0]
        distributions.append(
            node_mask[:, idx].flatten()
        )  # all node importances for features in group
        labels.append(group_names[g])
        means.append(mean_mask[idx].mean())  # mean across features in group

    # Plot violin plot
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.violinplot(data=distributions, cut=0, ax=ax)
    plt.xticks(range(3), labels)
    plt.ylabel("Feature importance")
    ax.set_title(f"Breast Cancer: XAI node {xai_node} · {chosen_model} · {config.get('xai_run', 'current')}\n"
                 "Feature importance distributions per group", pad=12)
    stem = f"Feature_importance_violin_node_{xai_node}_edges_{n_edges}_epo_{n_epo}_{chosen_model}"
    pd.DataFrame({
        'mask': np.repeat(np.arange(1, len(node_mask)+1), num_features),
        'feature_index': np.tile(np.arange(num_features), len(node_mask)),
        'group': np.tile(np.asarray(group_names)[group_ids], len(node_mask)),
        'importance': node_mask.ravel(),
    }).to_csv(Path(config.p_data)/f'{stem}.tsv', sep='\t', index=False)

    # Overlay means
    for i, m in enumerate(means):
        plt.scatter(
            i, m, color="red", marker="o", zorder=5, label="Mean" if i == 0 else ""
        )

    plt.legend()
    plt.tight_layout()
    ax.grid(axis='y', alpha=.3)
    fig.savefig(plot_local_path/f'{stem}.png', dpi=dpi, bbox_inches='tight')
    _save(
        fig,
        plot_local_path / f"{stem}.pdf",
        dpi,
    )
    plt.close()


def draw_xai_local_graph(
    G, sorted_ranking, idx_global, ei_sub, nodes_sub, chosen_model, config
):
    """
    Draw neighbourhood of chosen node
    """
    """
    Draw the explanation subgraph:
      - Nodes: only those in `sorted_ranking[:config.show_num_neighbours]`
      - Edges: only those provided in `ei_sub` (PyG edge_index, shape [2, E])
      - If `nodes_sub` is provided, it's an array/list mapping local -> global node ids.
    """
    new_nodes = []
    legend_elements = []
    node_color_map = {}
    plot_local_path = _as_path(config.p_plot)
    n_edges = config.n_edges
    n_epo = config.n_epo
    dpi = config.dpi

    s_rankings_draw = sorted_ranking[: config.show_num_neighbours]
    df_out_genes = pd.read_csv(config.p_out_genes, sep=" ", header=None)
    df_plotted_nodes = df_out_genes[df_out_genes.iloc[:, 0].isin(s_rankings_draw)]
    df_seed_nodes = df_out_genes[
        (df_out_genes.iloc[:, 0].isin(s_rankings_draw) & df_out_genes.iloc[:, 2] > 0.0)
    ]
    lst_seed_nodes = df_seed_nodes.iloc[:, 0].tolist()

    # Build node list + colors
    for n, data in G.nodes(data=True):
        if n not in s_rankings_draw:
            continue
        new_nodes.append(n)
        if n == idx_global:
            node_color_map[n] = "red"  # explainee node
        elif n in lst_seed_nodes:
            node_color_map[n] = "green"  # seed node
        else:
            node_color_map[n] = "tab:blue"  # others
        node_name = df_plotted_nodes[df_plotted_nodes.iloc[:, 0] == n]
        if not node_name.empty:
            label = f"{node_name.iloc[0, 0]}:{node_name.iloc[0, 1]}"
            legend_elements.append(
                Line2D([0], [0], marker="o", color="w", label=label, markersize=10)
            )

    # Normalize ei_sub to numpy
    import torch
    if isinstance(ei_sub, torch.Tensor):
        ei_np = ei_sub.detach().cpu().numpy()
    else:
        ei_np = np.asarray(ei_sub)

    assert ei_np.shape[0] == 2, "ei_sub must be shape [2, E]"

    # If nodes_sub is provided, map local -> global; else assume ei_sub uses global IDs already
    def to_global(i):
        return nodes_sub[i]

    # Build H with ONLY the edges supplied by ei_sub and ONLY among `new_nodes`
    new_nodes_set = set(new_nodes)
    H = nx.Graph()
    H.add_nodes_from(new_nodes_set)

    # Add edges (remove self-loops and duplicates naturally via Graph)
    src, dst = ei_np[0], ei_np[1]
    for u_loc, v_loc in zip(src, dst):
        u, v = to_global(u_loc), to_global(v_loc)
        if u == v:
            continue  # drop self-loops
        if u in new_nodes_set and v in new_nodes_set:
            H.add_edge(u, v)

    # If some nodes in `new_nodes` became isolated after filtering by ei_sub, keep them (already added above)

    # Colors in H's node order
    colors_in_order = [node_color_map.get(node, "tab:blue") for node in H.nodes()]

    # Layout on the small graph (stable seed for reproducibility)
    pos = nx.spring_layout(H, seed=42)

    fig, ax = plt.subplots(figsize=(11, 8))
    nx.draw(H, pos=pos, with_labels=True, node_color=colors_in_order,
            node_size=850, font_size=20, width=1.2, ax=ax)

    # Side legend
    if legend_elements:
        plt.legend(
            handles=legend_elements,
            title="Nodes", fontsize=27, title_fontsize=27,
            loc="center left",
            bbox_to_anchor=(1, 0.5),
        )

    plt.title(f"Explanation subgraph of {idx_global} node ({config.get('xai_prediction_group', 'LP')})")
    plt.grid(True)

    # Save
    _save(
        fig,
        plot_local_path
        / f"Explanation_local_subgraph_node_{idx_global}_edges_{n_edges}_epo_{n_epo}_{chosen_model}.pdf",
        dpi,
    )
    plt.close()
    return s_rankings_draw


def draw_xai_global_graph(G, sorted_ranking, idx_global, chosen_model, config):
    """
    Draw neighbourhood of chosen node
    """
    new_nodes = []
    legend_elements = []
    node_color_map = {}
    plot_local_path = _as_path(config.p_plot)
    n_edges = config.n_edges
    n_epo = config.n_epo
    dpi = config.dpi

    s_rankings_draw = sorted_ranking[: config.show_num_neighbours]
    df_out_genes = pd.read_csv(config.p_out_genes, sep=" ", header=None)
    df_plotted_nodes = df_out_genes[df_out_genes.iloc[:, 0].isin(s_rankings_draw)]
    df_seed_nodes = df_out_genes[
        (df_out_genes.iloc[:, 0].isin(s_rankings_draw) & df_out_genes.iloc[:, 2] > 0.0)
    ]
    print("Seed nodes in plotted nodes")
    print(df_seed_nodes)
    lst_seed_nodes = df_seed_nodes.iloc[:, 0].tolist()

    for enum, n in enumerate(G.nodes(data=True)):
        if n[0] not in s_rankings_draw:
            continue
        new_nodes.append(n[0])
        # assign color
        if n[0] == idx_global:
            node_color_map[n[0]] = "red"  # exlainable node
        elif n[0] in lst_seed_nodes:
            node_color_map[n[0]] = "green"  # seed node
        else:
            node_color_map[n[0]] = "tab:blue"  # others
        node_name = df_plotted_nodes[df_plotted_nodes.iloc[:, 0] == n[0]]
        label = f"{node_name.iloc[0, 0]}:{node_name.iloc[0, 1]}"
        legend_elements.append(
            Line2D([0], [0], marker="o", color="w", label=label, markersize=5)
        )
    K = G.subgraph(new_nodes)
    pos = nx.spring_layout(K)
    # extract colors in K's node order
    colors_in_order = [node_color_map[node] for node in K.nodes()]
    fig, ax = plt.subplots(figsize=(8, 6))
    nx.draw(K, pos=pos, with_labels=True, node_color=colors_in_order)
    plt.legend(
        handles=legend_elements,
        title="Nodes",
        loc="center left",
        bbox_to_anchor=(1, 0.5),
    )
    plt.title(f"Explanation subgraph of seed node :{idx_global}")
    plt.grid(True)
    # save subgraph plot
    _save(
        fig,
        plot_local_path
        / f"Explaination_global_subgraph_node_{idx_global}_edges_{n_edges}_epo_{n_epo}_{chosen_model}.pdf",
        dpi,
    )
    plt.close()


MODEL_COMPARISON_METRICS = {
    'best_val_acc': 'Validation accuracy',
    'te_acc': 'Test accuracy',
    'te_f1_macro': 'Macro F1',
    'te_f1_weighted': 'Weighted F1',
    'te_f1_micro': 'Micro F1',
    'te_precision': 'Precision (weighted)',
    'te_recall': 'Recall (weighted)',
}


def plot_model_comparison(results, models, config):
    """Compare this run's final metrics; missing/failed models appear as N/A."""
    if not config.get('MAKE_HEATMAP', True):
        return None
    metric_labels = MODEL_COMPARISON_METRICS
    metric_keys = list(metric_labels)
    rows = []
    for name in models:
        metrics = results.get(name, {})
        metrics = metrics if isinstance(metrics, dict) else {}
        row = []
        for key in metric_keys:
            value = metrics.get(key, np.nan)
            if isinstance(value, (list, tuple, np.ndarray)):
                value = value[-1] if len(value) else np.nan
            row.append(float(value) if value is not None else np.nan)
        rows.append(row)
    mat = np.asarray(rows, dtype=float)
    mat[~np.isfinite(mat)] = np.nan
    if not np.isfinite(mat).any():
        return None

    # Scores and annotations share the same fixed [0, 1] color scale.
    # Re-scaling across models exaggerates low scores and hides absolute values.
    A_norm = mat.copy()

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad('#dddddd')
    fig, ax = plt.subplots(figsize=(1.2 * len(metric_keys) + 2.5, 0.6 * len(models) + 2.5))
    try:
        im = ax.imshow(np.ma.masked_invalid(A_norm), aspect='auto', interpolation='nearest',
                       cmap=cmap, vmin=0., vmax=1.)
        ax.set_xticks(np.arange(len(metric_keys)))
        ax.set_yticks(np.arange(len(models)))
        ax.set_xticklabels(list(metric_labels.values()), rotation=30, ha='right')
        ax.set_yticklabels(models)
        for i in range(len(models)):
            for j in range(len(metric_keys)):
                value = mat[i, j]
                color = 'black'
                if np.isfinite(value):
                    r, g, b, _ = cmap(A_norm[i, j])
                    color = 'black' if .299 * r + .587 * g + .114 * b > .55 else 'white'
                ax.text(j, i, f'{value:.3f}' if np.isfinite(value) else 'N/A',
                        ha='center', va='center', fontsize=12, color=color)
        ax.set_xticks(np.arange(-.5, len(metric_keys), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(models), 1), minor=True)
        ax.grid(False)
        ax.grid(which='minor', color='white', linewidth=.6, alpha=.6)
        ax.tick_params(which='minor', bottom=False, left=False)
        ax.set_title('Models vs Metrics', pad=10)
        cbar = fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
        cbar.set_label('Metric score', labelpad=12)
        cbar.set_ticks(np.linspace(0., 1., 6))
        output = _as_path(config.p_plot)
        stem = f'Heatmap_avg_edges_{config.n_edges}_epochs_{config.n_epo}'
        # Save the same metric values used for both colors and annotations.
        pd.DataFrame(mat, index=pd.Index(models, name='model'), columns=metric_keys).to_csv(_as_path(config.get("p_data",config.p_plot)) / f'{stem}.csv')
        path = output / f'{stem}.pdf'
        _save(fig, path, config.dpi)
        print(f'Saved heatmap -> {path}', flush=True)
        return path
    finally:
        plt.close(fig)
