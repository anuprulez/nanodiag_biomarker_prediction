"""Render held-out NIAPU and GNN feature spaces from one archived AML run."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
from pipeline_support.training_runs import comparison_run, archived_generated_root, run_name
from train_gnn.model_settings import apply_model_settings
from post_evaluation_support.niapu_umap import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', default='run1')
    parser.add_argument('--model', choices=['PNA','GCN','GraphSAGE','GATv2','GraphTransformer'], default='PNA')
    args = parser.parse_args()
    dataset = args.config.resolve().parents[3]
    archive, config, models = comparison_run(dataset, run_name(args.run))
    if args.config.resolve() != (archive/'config.yaml').resolve():
        parser.error('The supplied configuration must belong to the selected run')
    if args.model not in models:
        parser.error(f'{args.model} missing from {archive.name}. Available models: {models}')
    current = apply_model_settings(config, args.model)
    source = archived_generated_root(dataset, archive, current, args.model)
    output = dataset/'generated/umap'/archive.name/args.model
    run(ROOT, current, archive.name, model=args.model, source=source, output=output,
        penultimate_pna=args.model == "PNA")


if __name__ == '__main__':
    main()
