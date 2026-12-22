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


def external_reference_results(root):
    """Locate the active reference tables without replacing historic cohort exports."""
    results = external_evaluation_root(root) / 'results'
    return results / 'TCGA-BRCA' if root.name == 'breast_cancer_analysis' else results


def panel_threshold(disease):
    """Minimum absolute external methylation difference for the five-run panel."""
    return {'BC': 0.20, 'AML': 0.20}[disease]
