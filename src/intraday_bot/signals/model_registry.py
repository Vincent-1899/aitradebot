"""
ModelRegistry — version-safe model artifact loader and resolver.

The ``ModelRegistry`` is the single source of truth for which model
artifacts exist, where they live on disk, and which are active for
inference. It is not responsible for training.

Responsibilities:
  - Maintain a catalogue of ``ModelMetadata`` descriptors.
  - Load concrete ``BaseSignalModel`` instances on demand (lazy).
  - Support hot-swap: a new artifact for the same ``model_id`` can be
    loaded without restarting the process.
  - Resolve regime-conditional model sets: ``get_active_models(regime)``
    returns models whose ``ModelMetadata.regime_weights`` contain the
    current regime (or all models if ``regime_weights`` is empty).
  - Validate that model IDs are consistent between metadata and instance.

Registry contract:
  - Models are registered with ``register(metadata, model_instance)``.
  - ``load_all()`` attempts to load every registered active model.
    Load failures do not raise — they are logged and the model falls back
    to its rule-based fallback path.
  - ``get(model_id)`` returns the ``BaseSignalModel`` instance regardless
    of load status (fallback path is always available).
  - ``swap(model_id, new_metadata, new_instance)`` atomically replaces
    a model with a new version (thread-safe).

Thread safety:
  All mutations use a ``threading.RLock``. The ``_load_model`` helper
  receives the model object directly rather than re-looking it up by ID,
  which eliminates the race window between a ``swap()`` and a concurrent
  ``load()`` call.
"""

from __future__ import annotations

import threading
from typing import Optional

import structlog

from intraday_bot.signals.base_model import (
    BaseSignalModel,
    ModelMetadata,
)

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class ModelRegistry:
    """
    Central model catalogue and loader.

    Args:
        auto_load: If ``True``, calling ``register()`` immediately attempts
                   to load the model artifact. Default ``False``.
    """

    def __init__(self, auto_load: bool = False) -> None:
        self._auto_load = auto_load
        self._models: dict[str, BaseSignalModel] = {}
        self._strategy_models: dict[tuple[str, object], object] = {}
        self._strategy_versions: dict[tuple[str, object], str] = {}
        self._lock = threading.RLock()
        logger.info("model_registry_created", auto_load=auto_load)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, *args, **kwargs) -> None:
        """
        Register either:
        - an artifact-backed model via register(metadata, model), or
        - a simple strategy model via register(strategy_id, regime, model, version)
          or keyword equivalents.
        """
        if args and isinstance(args[0], ModelMetadata):
            if len(args) != 2 or kwargs:
                raise TypeError(
                    "register(metadata, model) does not accept extra arguments."
                )
            metadata = args[0]
            model = args[1]
            self._register_artifact_model(metadata, model)
            return

        if kwargs:
            try:
                strategy_id = kwargs["strategy_id"]
                regime = kwargs["regime"]
                model = kwargs["model"]
                version = kwargs["version"]
            except KeyError as exc:
                raise TypeError(
                    "register() requires strategy_id, regime, model, and version."
                ) from exc
        else:
            if len(args) != 4:
               raise TypeError(
                    "register() expects either (metadata, model) or "
                    "(strategy_id, regime, model, version)."
                )
            strategy_id, regime, model, version = args

        key = (str(strategy_id), regime)
        with self._lock:
            self._strategy_models[key] = model
            self._strategy_versions[key] = str(version)
            logger.info(
                "model_registry_strategy_registered",
                strategy_id=str(strategy_id),
                regime=str(regime),
                version=str(version),
            )

    # ------------------------------------------------------------------
    # Loading — internal helper takes a direct model reference
    # ------------------------------------------------------------------

    def _load_model(self, model: BaseSignalModel) -> bool:
        """
        Load *model* by calling its ``load()`` method directly.

        Takes a direct object reference rather than looking up by ID, which
        eliminates the race condition between ``swap()`` replacing the dict
        entry and a concurrent ``load()`` picking up the new object.

        Returns:
            ``True`` if ``model.is_loaded`` after the call; ``False`` otherwise.
        """
        try:
            model.load()
            logger.info(
                "model_loaded",
                model_id=model.model_id,
                is_loaded=model.is_loaded,
            )
            return model.is_loaded
        except Exception:
            logger.exception(
                "model_registry_load_error",
                model_id=model.model_id,
            )
            return False

    def load(self, model_id: str) -> bool:
        """
        Load the artifact for *model_id*.

        Captures the model reference under the lock before releasing it, so
        a concurrent ``swap()`` during loading operates on the correct object.

        Returns:
            ``True`` if loaded successfully; ``False`` otherwise.
        """
        with self._lock:
            model = self._models.get(model_id)

        if model is None:
            logger.error("model_registry_load_unknown_model", model_id=model_id)
            return False

        # Load using direct reference — not re-fetched from dict
        return self._load_model(model)

    def load_all(self) -> dict[str, bool]:
        """
        Attempt to load all registered active models.

        Captures all model references under the lock as a snapshot, then
        loads each outside the lock so individual load times do not block
        registry mutations.

        Returns:
            ``{model_id: success_bool}`` for every active model.
        """
        with self._lock:
            active_models: list[BaseSignalModel] = [
                m for m in self._models.values() if m.metadata.active
            ]

        results: dict[str, bool] = {}
        for model in active_models:
            results[model.model_id] = self._load_model(model)

        loaded = sum(1 for ok in results.values() if ok)
        logger.info(
            "model_registry_load_all_complete",
            total=len(results),
            loaded=loaded,
            failed=len(results) - loaded,
        )
        return results

    # ------------------------------------------------------------------
    # Hot-swap
    # ------------------------------------------------------------------

    def swap(
        self,
        model_id: str,
        new_metadata: ModelMetadata,
        new_model: BaseSignalModel,
        auto_load: bool = True,
    ) -> None:
        """
        Atomically replace a registered model with a new version.

        Captures the new model reference while the lock is held, then
        releases the lock before loading, so the load operation (which may
        take seconds for a large artifact) does not block inference.

        Args:
            model_id:     Model to replace. Must be registered.
            new_metadata: Metadata for the new version.
            new_model:    New ``BaseSignalModel`` instance.
            auto_load:    Load the new model immediately after swap.

        Raises:
            KeyError: If *model_id* is not registered.
        """
        with self._lock:
            if model_id not in self._models:
                raise KeyError(
                    f"Cannot swap: model_id '{model_id}' is not registered."
                )
            old_version = self._models[model_id].metadata.version
            self._models[model_id] = new_model
            logger.info(
                "model_swapped",
                model_id=model_id,
                old_version=old_version,
                new_version=new_metadata.version,
            )
            model_ref = new_model if auto_load and new_metadata.active else None

        if model_ref is not None:
            self._load_model(model_ref)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, model_id: str) -> Optional[BaseSignalModel]:
        """
        Return the ``BaseSignalModel`` for *model_id*, or ``None``.

        The returned model may or may not be loaded — callers use
        ``model.predict()`` which handles fallback transparently.
        """
        with self._lock:
            return self._models.get(model_id)

    def _register_artifact_model(
        self,
        metadata: ModelMetadata,
        model: BaseSignalModel,
    ) -> None:
        if model.model_id != metadata.model_id:
            raise ValueError(
                f"model.model_id='{model.model_id}' does not match "
                f"metadata.model_id='{metadata.model_id}'."
            )

        with self._lock:
            if metadata.model_id in self._models:
                logger.warning(
                    "model_registry_overwriting_existing_model",
                    model_id=metadata.model_id,
                )
            self._models[metadata.model_id] = model
            logger.info(
                "model_registered",
                model_id=metadata.model_id,
                backend=metadata.backend.value,
                version=metadata.version,
                artifact_path=metadata.artifact_path,
            )
            model_ref = model if self._auto_load and metadata.active else None

        if model_ref is not None:
            self._load_model(model_ref)


    def get_model(self, strategy_id: str, regime) -> object | None:
        with self._lock:
            return self._strategy_models.get((str(strategy_id), regime))

    def list_strategies(self) -> list[str]:
        with self._lock:
            return sorted({strategy_id for strategy_id, _ in self._strategy_models})

    def get_active_models(
        self,
        regime: Optional[str] = None,
    ) -> list[BaseSignalModel]:
        """
        Return all active models, optionally filtered by regime.

        Models with an empty ``regime_weights`` dict are active in all
        regimes. Models with a non-empty dict are only returned when
        *regime* is in their weights dict.

        Args:
            regime: ``RegimeLabel.value`` string. ``None`` returns all active.

        Returns:
            List of active ``BaseSignalModel`` instances.
        """
        with self._lock:
            models = [m for m in self._models.values() if m.metadata.active]

        if regime is None:
            return models

        filtered = []
        for m in models:
            weights = m.metadata.regime_weights
            if not weights or regime in weights:
                filtered.append(m)
        return filtered

    def get_regime_weight(self, model_id: str, regime: Optional[str]) -> float:
        """
        Return the regime-conditional weight for *model_id*.

        Falls back to ``1.0`` if the model is not registered, if
        ``regime_weights`` is empty (model has uniform weight), or if
        *regime* is not in ``regime_weights``.
        """
        with self._lock:
            model = self._models.get(model_id)

        if model is None:
            return 1.0

        weights = model.metadata.regime_weights
        if not weights or regime is None:
            return 1.0
        return float(weights.get(regime, 1.0))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def list_models(self) -> list[dict]:
        """Return a summary list of all registered models for reporting."""
        with self._lock:
            return [
                {
                    "model_id": m.model_id,
                    "backend": m.metadata.backend.value,
                    "version": m.metadata.version,
                    "active": m.metadata.active,
                    "is_loaded": m.is_loaded,
                    "artifact_path": m.metadata.artifact_path,
                }
                for m in self._models.values()
            ]

    def all_loaded(self) -> bool:
        """``True`` if all active models are loaded."""
        with self._lock:
            return all(
                m.is_loaded
                for m in self._models.values()
                if m.metadata.active
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._models)

    def __repr__(self) -> str:
        with self._lock:
            ids = list(self._models.keys())
        return f"ModelRegistry(models={ids})"