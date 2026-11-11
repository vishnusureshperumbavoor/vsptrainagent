"""Publishing trained artifacts to the Hugging Face Hub.

``huggingface_hub`` is imported lazily: the thin host and the GPU box can train
and quantize without it, and only the network call needs the package.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from vsptrainagents import security
from vsptrainagents.hub.cards import render_model_card


class HubNotConfigured(RuntimeError):
    """Raised when no Hub token is available or the client is not installed."""


def _api(token: str, api_factory: Callable[..., Any] | None = None) -> Any:
    if api_factory is not None:
        return api_factory(token=token)
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise HubNotConfigured(
            "huggingface_hub is not installed: pip install huggingface_hub"
        ) from exc
    return HfApi(token=token)


def publish_folder(
    local_dir: str | Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = True,
    card_markdown: str | None = None,
    commit_message: str = "vsptrainagents: publish fine-tuned model",
    api_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Create the repo (if needed), optionally write a card, upload everything."""
    local = Path(local_dir).expanduser()
    if not local.is_dir():
        raise FileNotFoundError(f"artifact directory not found: {local}")
    if not any(local.iterdir()):
        raise ValueError(f"artifact directory is empty: {local}")

    target = security.validate_repo_id(repo_id)
    try:
        resolved_token = security.require_hf_token(token)
    except ValueError as exc:
        raise HubNotConfigured(str(exc)) from exc

    api = _api(resolved_token, api_factory=api_factory)
    api.create_repo(repo_id=target, repo_type="model", private=private, exist_ok=True)

    if card_markdown:
        (local / "README.md").write_text(card_markdown, encoding="utf-8")

    api.upload_folder(
        repo_id=target,
        repo_type="model",
        folder_path=str(local),
        commit_message=commit_message,
    )
    return {
        "repo_id": target,
        "url": f"https://huggingface.co/{target}",
        "private": private,
        "files": sorted(path.name for path in local.iterdir()),
    }


def publish_training_output(
    local_dir: str | Path,
    repo_id: str,
    *,
    name: str,
    base_model: str,
    dataset: str,
    quantize: str | None = None,
    metrics: Mapping[str, float] | None = None,
    token: str | None = None,
    private: bool = True,
    api_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Publish an artifact folder with a generated model card."""
    card = render_model_card(
        name=name,
        base_model=base_model,
        dataset=dataset,
        metrics=metrics,
        quantize=quantize,
    )
    return publish_folder(
        local_dir,
        repo_id,
        token=token,
        private=private,
        card_markdown=card,
        commit_message=f"vsptrainagents: {name}",
        api_factory=api_factory,
    )


def list_models(
    namespace: str,
    *,
    token: str | None = None,
    limit: int = 50,
    api_factory: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """List model repos in a namespace."""
    resolved_token = security.require_hf_token(token)
    api = _api(resolved_token, api_factory=api_factory)
    models = api.list_models(author=namespace, sort="lastModified", limit=limit)
    return [
        {
            "repo_id": getattr(model, "id", str(model)),
            "last_modified": str(getattr(model, "lastModified", "")),
            "private": bool(getattr(model, "private", False)),
        }
        for model in models
    ]
