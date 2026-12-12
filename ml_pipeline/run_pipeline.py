"""Run every pipeline stage in order, from raw simulation to scored model.

Convenience entry point so a reviewer can reproduce the whole experiment with
one command instead of five:

    python -m ml_pipeline.run_pipeline

Stages already completed are skipped unless --force is passed, which makes it
safe to re-run after an interruption.

    python -m ml_pipeline.run_pipeline --force      # rebuild everything
    python -m ml_pipeline.run_pipeline --from train # resume at training
"""

import argparse
import time

from ml_pipeline import config

STAGES = ['generate', 'clean', 'graph', 'train', 'evaluate']


def _run(name: str) -> None:
    """Import and execute one stage, keeping heavy imports lazy."""
    if name == 'generate':
        from ml_pipeline import generate_dataset
        generate_dataset.main()
    elif name == 'clean':
        from ml_pipeline import dtw_cleaner
        dtw_cleaner.main()
    elif name == 'graph':
        from ml_pipeline import graph_builder
        graph_builder.build_graph()
    elif name == 'train':
        from ml_pipeline import train_stgat
        train_stgat.main()
    elif name == 'evaluate':
        from ml_pipeline import evaluate_model
        evaluate_model.main()


# The artefact that proves a stage has already run.
OUTPUTS = {
    'generate': config.RAW_CSV,
    'clean': config.CLEAN_CSV,
    'graph': config.GRAPH_PKL,
    'train': config.MODEL_PTH,
    'evaluate': config.METRICS_JSON,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true',
                        help='re-run stages even if their output already exists')
    parser.add_argument('--from', dest='start', choices=STAGES, default=STAGES[0],
                        help='start at this stage instead of the beginning')
    args = parser.parse_args()

    config.ensure_dataset_dir()
    selected = STAGES[STAGES.index(args.start):]

    for position, stage in enumerate(selected, start=1):
        header = f'[{position}/{len(selected)}] {stage}'
        if not args.force and OUTPUTS[stage].exists():
            print(f'\n{header}: skipped, {OUTPUTS[stage].name} already exists (use --force to rebuild)')
            continue

        print(f"\n{'=' * 70}\n{header}\n{'=' * 70}")
        started = time.time()
        _run(stage)
        print(f'-- {stage} finished in {time.time() - started:.1f}s')

    print('\nPipeline complete. Start the web application with:')
    print('  python manage.py runserver')


if __name__ == '__main__':
    main()
