"""Training engines and run planning."""

from vsptrainagents.trainers.planner import (
    TrainingPlan,
    TrainingSpec,
    plan_training,
    validate_spec,
)

__all__ = [
    "TrainingPlan",
    "TrainingSpec",
    "plan_training",
    "train_persona",
    "validate_spec",
]


def __getattr__(name: str):
    """Keep ``python -m vsptrainagents.trainers.persona`` free of import warnings."""
    if name == "train_persona":
        from vsptrainagents.trainers.persona import train_persona

        return train_persona
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
