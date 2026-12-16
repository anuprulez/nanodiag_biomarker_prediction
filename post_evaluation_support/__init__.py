"""Shared fixed-panel follow-up for AML and breast cancer."""


def result_root(dataset):
    """BC stores its reports directly in generated. Preserve the AML layout."""
    return dataset / ('generated' if dataset.parent.name == 'breast_cancer_analysis' else 'accumulated_results')


def evaluation_summary(dataset):
    root = result_root(dataset)
    return root / ('evaluation_summary' if root.name == 'generated' else 'evaluation')
