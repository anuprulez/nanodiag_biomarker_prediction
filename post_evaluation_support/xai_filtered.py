"""Build temporary panels for PNA composites from the original explanation."""
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import networkx as nx
import pymupdf


def graph_endpoint(page, nodes, source):
    # Adjacent labels can merge when extracted as words.
    positions = {}
    for span in page.get_texttrace():
        label = ''.join(chr(char[0]) for char in span['chars'])
        if label.isdigit() and int(label) in nodes:
            x0, y0, x1, y1 = span['bbox']
            positions[int(label)] = pymupdf.Point((x0+x1)/2, (y0+y1)/2)
    if positions.keys() != nodes.keys():
        raise ValueError(f'Could not locate all XAI graph labels in {source}')

    def endpoint(point):
        node = min(positions, key=lambda n: abs(positions[n]-point))
        return node if abs(positions[node]-point) < 6 else None

    return endpoint


def filtered_graph(source, nodes, local, center, correlations=None):
    # NetworkX writes each undirected edge as a line between node centers.
    # Match endpoints BEFORE filtering so removed edges cannot be reassigned.
    with pymupdf.open(source) as doc:
        page = doc[0]
        endpoint = graph_endpoint(page, nodes, source)
        graph = nx.Graph()
        graph.add_node(center, color='red')
        for row in local.itertuples():
            graph.add_node(row.neighbor_node_id,
                           color='green' if row.seed_score > 0 else 'tab:blue')
        for path in page.get_drawings():
            if path['type'] == 's' and len(path['items']) == 1 and path['items'][0][0] == 'l':
                _, start, end = path['items'][0]
                u, v = endpoint(start), endpoint(end)
                if u in graph and v in graph and u != v:
                    if correlations is None or correlations.at[nodes[u], nodes[v]] >= .5:
                        graph.add_edge(u, v)

    if correlations is not None:
        graph = graph.subgraph(nx.node_connected_component(graph, center)).copy()

    fig, ax = plt.subplots(figsize=(11, 8))
    nx.draw(graph, pos=nx.spring_layout(graph, seed=42), with_labels=True,
            node_color=[graph.nodes[n]['color'] for n in graph],
            node_size=1200, font_size=18, ax=ax)
    handles = [plt.Line2D([], [], marker='o', linestyle='', color=graph.nodes[n]['color'],
                          label=f'{n}:{nodes[n]}') for n in graph]
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1, .5), fontsize=20)
    return fig


def render_filtered(source, output, center, nodes, local, results, comparison,
                    method, dpi, group, bar_plot, scatter_plot, compose):
    local = local.loc[local.correlation.gt(.5)]
    bars = results.loc[results.correlation.gt(.5)]
    with TemporaryDirectory() as folder:
        def save(fig, name):
            path = Path(folder)/name
            with plt.rc_context({'pdf.fonttype': 42}):
                fig.savefig(path, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            return path

        graph = save(filtered_graph(source, nodes, local, center), 'graph.pdf')
        bar = bar_plot(bars, center, nodes[center], method)
        if bars.empty:
            bar.axes[0].text(.5, .65, 'No correlations > 0.5', ha='center',
                             transform=bar.axes[0].transAxes, fontsize=28)
        bar_path = save(bar, 'bars.pdf')
        delta = None
        if comparison is not None:
            selected = comparison.node_id.isin([center, *local.neighbor_node_id])
            subset = comparison.loc[selected]
            if subset.matched_external.any():
                scatter = scatter_plot(subset, center, nodes[center])
            else:
                scatter, ax = plt.subplots(figsize=(14, 11))
                ax.axis('off')
                ax.text(.5, .5, 'No matched cohort measurements', ha='center', fontsize=28)
            delta = save(scatter, 'delta.pdf')
        compose(graph, bar_path, delta, output, center, nodes[center], dpi, group)


def render_rn(source, bars, output, center, nodes, profiles, table, method, dpi, compose):
    """Show only the RN component after edge filtering, preserving all seed bars."""
    correlations = profiles.loc[list(nodes.values())].T.corr(method=method, min_periods=3)
    neighbors = table.loc[[n for n in nodes if n != center], ['seed_score']]
    local = neighbors.rename_axis('neighbor_node_id').reset_index()
    with TemporaryDirectory() as folder:
        graph = Path(folder)/'graph.pdf'
        fig = filtered_graph(source, nodes, local, center, correlations)
        with plt.rc_context({'pdf.fonttype': 42}):
            fig.savefig(graph, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        compose(graph, bars, None, output, center, nodes[center], dpi, prediction_group='RN')
