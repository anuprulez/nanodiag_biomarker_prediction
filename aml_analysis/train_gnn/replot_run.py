"""Replot a trusted local training archive without fitting models."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import yaml

import plot_gnn


def render(run):
    root = run / "generated"
    data = root / "data"
    config = SimpleNamespace(**yaml.safe_load((run / "config.yaml").read_text()))
    config.p_plot = root / "plots"
    config.p_plot.mkdir(exist_ok=True)
    table, = data.glob("Heatmap_avg_edges_*.csv")
    metrics = pd.read_csv(table, index_col="model")
    fig, ax = plt.subplots(figsize=(13, 7))
    sns.heatmap(metrics, annot=True, fmt=".3f", vmin=0, vmax=1, ax=ax, cmap="viridis")
    ax.set_title("Models vs Metrics")
    fig.savefig(config.p_plot / table.with_suffix(".pdf").name, bbox_inches="tight")
    plt.close(fig)

    for model in metrics.index:
        print(run.name, model, flush=True)

        def load(key):
            path = root / "models" / f"{key}_aml_{model}.pt"
            return torch.load(path, map_location="cpu", weights_only=False)

        true, pred = load("true_labels"), load("pred_labels")
        plot_gnn.plot_confusion_matrix(true, pred, model, config)
        if (root / "models" / f"data_aml_{model}.pt").exists():
            graph = load("data")
            mask = graph.test_mask == 1
            x, y = graph.x[mask], graph.y[mask]
            del graph
            title = f"UMAP of raw features (NeDBIT + DNA Methylation): {model}"
            history = json.loads((data / f"all_metrics_{model}.json").read_text())
            plot_gnn.plot_loss_acc(history["completed_epochs"], history["tr_loss"],
                                   history["val_loss"], history["tr_acc"], history["val_acc"],
                                   model, config)
            for key, layer in (("embed_conv", "PNAConv4"), ("embed_batch_norm", "BatchNorm1d")):
                plot_gnn.plot_node_embed(load(key), true, pred, model, config, layer)
        else:
            test = pd.read_csv(data / f"test_predictions_{model}.csv")
            frame = pd.read_csv(data / f"df_nebit_dnam_features_aml_{model}.csv", index_col="name")
            subset = frame.loc[test.name]
            x = subset.drop(columns="labels").to_numpy(dtype=np.float32)
            y = test.true.to_numpy()
            np.testing.assert_array_equal(subset.labels.to_numpy() - 1, y)
            title = f"UMAP of input features: {model}"
        plot_gnn.plot_features(x, y, model, config, title, "test_before_GNN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    render(parser.parse_args().run)
