"""vsptrainagents — independent fine-tuning, quantization & publishing harness.

The package deliberately imports nothing heavy at module import time.  A thin
laptop, a CI runner and a JarvisLabs GPU box all execute the same modules; only
the functions that train import ``torch`` / ``transformers``.
"""

__version__ = "1.0.0"
__author__ = "Vishnu Suresh Perumbavoor"

__all__ = [
    "clean_jsonl",
    "clean_samples",
    "mask_pii",
    "parse_whatsapp_chats",
    "plan_training",
    "train_persona",
    "__version__",
]


def __getattr__(name: str):
    """Lazy exports keep ``python -m vsptrainagents.trainers.persona`` cheap."""
    if name in {"parse_whatsapp_chats", "mask_pii"}:
        from vsptrainagents.datasets.whatsapp import mask_pii, parse_whatsapp_chats

        return {"parse_whatsapp_chats": parse_whatsapp_chats, "mask_pii": mask_pii}[name]
    if name in {"clean_jsonl", "clean_samples"}:
        from vsptrainagents.datasets.clean import clean_jsonl, clean_samples

        return {"clean_jsonl": clean_jsonl, "clean_samples": clean_samples}[name]
    if name == "train_persona":
        from vsptrainagents.trainers.persona import train_persona

        return train_persona
    if name == "plan_training":
        from vsptrainagents.trainers.planner import plan_training

        return plan_training
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
