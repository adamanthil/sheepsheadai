"""Reinforcement-learning building blocks the trainers are assembled from:
the population episode runtime and committee-search pooling
(pfsp_runtime), search-corpus shard reading (corpus_rows), the
target-entropy controller,
the leaster watchdog, and seeding/CSV/plot helpers (training_utils).

Layering: imports only core, agent and search. Trainer configuration
(config) and the program's decision rules (stop_rules) stay in
``sheepshead.training`` beside the trainers they control.
"""
