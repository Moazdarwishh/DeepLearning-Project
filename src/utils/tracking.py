from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class Tracker(ABC):
    """Minimal interface every tracking backend implements."""

    @abstractmethod
    def start_run(self, run_name: str, config: dict[str, Any], tags: list[str] | None = None) -> None: ...

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...

    @abstractmethod
    def log_artifact(self, path: str | Path) -> None: ...

    @abstractmethod
    def end_run(self) -> None: ...



class NoOpTracker(Tracker):
    """Tracker that does nothing (tracking.backend = none)."""

    def start_run(self, run_name, config, tags=None):
        print(f"[tracking:none] run '{run_name}' started")

    def log_metrics(self, metrics, step=None):
        pass

    def log_artifact(self, path):
        pass

    def end_run(self):
        pass


class MLflowTracker(Tracker):
    def __init__(self, project: str, tracking_uri: str | None = None):
        import mlflow
        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(project)

    def start_run(self, run_name, config, tags=None):
        self._mlflow.start_run(run_name=run_name)
        self._mlflow.log_params({k: str(v) for k, v in config.items()})
        if tags:
            self._mlflow.set_tags({t: "true" for t in tags})

    def log_metrics(self, metrics, step=None):
        self._mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path):
        self._mlflow.log_artifact(str(path))

    def end_run(self):
        if self._mlflow.active_run():
            self._mlflow.end_run()


def build_tracker(backend: str | None, project: str, tracking_uri: str | None = None) -> Tracker:
    backend = (backend or "none").lower()
    if backend == "mlflow":
        return MLflowTracker(project, tracking_uri)
    if backend in {"none", "noop", ""}:
        return NoOpTracker()
    raise ValueError(f"Unknown tracking backend '{backend}' (use mlflow | none)")
