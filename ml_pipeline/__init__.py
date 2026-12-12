"""ST-GAT machine-learning pipeline.

Five stages, each a runnable module, each reading the previous stage's output
from `dataset/`:

    generate_dataset  simulate mobile-signalling OD records
    dtw_cleaner       drop anomalous days using Dynamic Time Warping
    graph_builder     turn zones and flows into a weighted directed graph
    train_stgat       fit the spatio-temporal graph attention network
    evaluate_model    score the checkpoint on the held-out period

Supporting modules:

    config    all paths and hyper-parameters
    features  the shared raw-rows -> tensors transformation
    stgat_model  the network definition

Run a stage from the project root, for example:

    python -m ml_pipeline.train_stgat
"""
