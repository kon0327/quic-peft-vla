"""Model-independent QuIC primitives; no benchmark or host-model imports."""

from .adapter import (
    COMPOUND_APPLICATIONS, EXPLICIT_BLOCKDIAG, IMPLICIT_C2,
    AdapterConfig, CompoundOperator, OrthogonalBase, QuICLinear, QuICConv2d,
    adapter_manifest, adapter_parameters, compound_application, compound_matrix, disabled_adapters,
    inject, load_adapter, merge_adapters, save_adapter, saved_compound_application, set_compound_application,
    use_compound_application,
)

__all__ = [
    "COMPOUND_APPLICATIONS", "EXPLICIT_BLOCKDIAG", "IMPLICIT_C2", "compound_application",
    "saved_compound_application", "set_compound_application", "use_compound_application",
    "AdapterConfig", "CompoundOperator", "OrthogonalBase", "QuICLinear", "QuICConv2d",
    "adapter_manifest", "adapter_parameters", "compound_matrix", "disabled_adapters",
    "inject", "load_adapter", "merge_adapters", "save_adapter",
]
