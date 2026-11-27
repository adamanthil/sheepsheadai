"""Architecture registry for PPO network variants.

Each named ``ArchitectureSpec`` bundles the three network factories
(encoder / actor / critic) that ``PPOAgent`` uses to build itself. The
default ``full`` spec constructs byte-for-byte the same networks as the
pre-registry code, so existing checkpoints and training behavior are
unchanged; every other spec is a perceiver-family variant. The registry
holds only architectures carried by a checkpoint in models/ or used as a
runtime default.

Adding a variant = one ``register(ArchitectureSpec(...))`` call; the spec's
``name`` field is the registry key, and the trainers, checkpoint metadata
(``arch`` key), and ``ppo.load_agent`` pick it up by name. Workers and
subprocesses receive the architecture *name*, never the spec object.
"""
