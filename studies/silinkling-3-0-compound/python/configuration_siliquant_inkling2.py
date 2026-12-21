"""Configuration for SilInkling (siliquant-hf-v1 + Global HYST_2 + Schmitt-PAC).

Uses distinct ``model_type = "siliquant_inkling2"`` so loaders fail closed when
``trust_remote_code=True`` is omitted, while inheriting ``Inkling2LoopConfig``.
Backward-compatible with SilInkling-2-Mini-FormA and SilInkling-3.0 checkpoints.
"""
from __future__ import annotations

from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig


class SiliquantInkling2Config(Inkling2LoopConfig):
    model_type = "siliquant_inkling2"

    def __init__(
        self,
        siliquant_format_version: str = "siliquant-hf-v1",
        siliquant_layer_map: dict | None = None,
        hyst2_cache_config: dict | None = None,
        siliquant_include_vision: bool = False,
        schmitt_pac_config: dict | None = None,
        silinkling_lineage: dict | None = None,
        **kwargs,
    ) -> None:
        kwargs.pop("quantization_config", None)
        super().__init__(**kwargs)
        self.siliquant_format_version = siliquant_format_version
        self.siliquant_layer_map = siliquant_layer_map or {}
        self.hyst2_cache_config = hyst2_cache_config or {}
        self.siliquant_include_vision = bool(siliquant_include_vision)
        self.schmitt_pac_config = schmitt_pac_config or {}
        self.silinkling_lineage = silinkling_lineage or {}
