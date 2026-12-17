"""Shared fixed-panel follow-up for AML and breast cancer."""


def result_root(dataset):
    """Both disease pipelines store active reports directly in generated."""
    return dataset / ('generated' if dataset.parent.name in ('breast_cancer_analysis','aml_analysis') else 'accumulated_results')


def evaluation_summary(dataset):
    root = result_root(dataset)
    return root / ('evaluation_summary' if root.name == 'generated' else 'evaluation')


def external_evaluation_root(root):
    """Locate the disease's shared external reference inputs and scripts."""
    return root / ('external_evaluation' if root.name in ('aml_analysis', 'breast_cancer_analysis') else 'evaluation')
