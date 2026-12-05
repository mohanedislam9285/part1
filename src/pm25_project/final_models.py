"""Part 2 model scope: the assigned CNN-LSTM only.

This module intentionally contains no alternate learned estimator. Persistence or
seasonal baselines are not trained as models in the final CNN-LSTM-only workflow.
"""

MODEL_ROSTER = ["cnn_lstm"]
FAMILY_COVERAGE = {
    "assigned_model": ["cnn_lstm"],
}
TABULAR_SEARCH_SPACE = {}
ENSEMBLE_MEMBERS = []
