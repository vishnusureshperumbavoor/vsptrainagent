"""CLI command groups.

Each module owns its parser registration and its handler; ``cli.py`` only wires
them together.
"""

from vsptrainagents.commands import dataset, doctor, gpu, publish, train

__all__ = ["dataset", "doctor", "gpu", "publish", "train"]
