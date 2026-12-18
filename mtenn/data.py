"""
Class for describing the inputs that get passed to models. The goal is to formalize
the inputs that are expected by any :py:class:`mtenn.model.Model` subclass to better
unify the framework.
"""
from collections import namedtuple

import torch

# from pydantic import BaseModel, Field, field_validator, model_validator

"""
namedtuple class that defines expected/available input across models. All data is
expected to be a ``torch.Tensor`` with shape (N, ...) for N nodes/edges, other than
target related data:
 - ``node_features``/``edge_features``: features that serve as inputs to the model,
 these will be the inputs/outputs for each successive layer of the model
 - ``node_attributes``/``edge_attributes``: constant descriptors of nodes/edges, these
 don't change with model layers
 - ``position``: positions of each node
 - ``batch``: batch for each node
 - ``edge_index``: precomputed edges
 - ``ligand_index``: boolean index noting which nodes belong to the ligand (True) vs the
 protein (False)
 - ``target``: target value for this input, multiple targets can be provided by passing
 data in the shape of (1, M) for M targets
 - ``target_in_range``: for semiquantitative assays, target value can either be below
 the assay range (-1), within the assay range (0), or above the assay range (1), should
 be in the same shape as ``target``
 - ``target_stderr``: standard error for the target value, should be in the same shape
 as ``target``
"""
_feature_names = [
    "node_features",
    "node_attributes",
    "edge_features",
    "edge_attributes",
    "position",
    "batch",
    "edge_index",
    "ligand_index",
    "target",
    "target_in_range",
    "target_stderr",
]
ModelInput = namedtuple(
    "ModelInput", _feature_names, defaults=[None] * len(_feature_names)
)


# class ModelInput(BaseModel):
#     model_config = {"frozen": True}

#     node_features: torch.Tensor = Field(
#         ...,
#         type=torch.Tensor,
#         description=(
#             "Features that serve as node inputs to the model. These will be "
#             "the inputs/outputs for each successive layer of the model"
#         ),
#     )
#     node_attributes: torch.Tensor | None = Field(
#         None,
#         type=torch.Tensor,
#         description=(
#             "Constant descriptors of nodes that won't change with model layers"
#         ),
#     )
#     edge_features: torch.Tensor | None = Field(
#         None,
#         type=torch.Tensor,
#         description=(
#             "Features that serve as edge inputs to the model. These will be "
#             "the inputs/outputs for each successive layer of the model"
#         ),
#     )
#     edge_attributes: torch.Tensor | None = Field(
#         None,
#         type=torch.Tensor,
#         description=(
#             "Constant descriptors of edges that won't change with model layers"
#         ),
#     )
#     position: torch.Tensor | None = Field(
#         None,
#         type=torch.Tensor,
#         description=(
#             "Constant descriptors of edges that won't change with model layers"
#         ),
#     )
#     batch: torch.Tensor | None = Field(
#         None, type=torch.Tensor, description="Batch labels"
#     )
#     edge_index: torch.Tensor | None = Field(
#         None, type=torch.Tensor, description="Indices for edges between the nodes"
#     )
#     ligand_index: torch.Tensor | None = Field(
#         None,
#         type=torch.Tensor,
#         description="Boolean index for which nodes correspond to ligand atoms",
#     )

#     @field_validator("*", mode="after")
#     def enforce_dimensionality(cls, value: torch.Tensor):
#         """
#         Some data (eg ligand_index) may be 1D, want to make sure everything is at least
#         2D of shape (N, ...)
#         """
#         if value.dim() < 2:
#             return value.reshape((-1, 1))


def collate_model_inputs(inputs: ModelInput | list[ModelInput]):
    if isinstance(inputs, ModelInput):
        # In the case that automatic batching is disabled, will only receive one input,
        # can just return it
        return inputs

    for n in _feature_names:
        comp_values = [getattr(inp, n) is None for inp in inputs]
        # Either all values must be None or none of the values are None
        if not (all(comp_values) or (not any(comp_values))):
            raise ValueError(f"Incompatible batched input values at field {n}")

    output_batch_label = torch.tensor(
        [i for i, inp in enumerate(inputs) for _ in range(inp.node_features.shape[0])],
        dtype=torch.int32,
    )

    # Only need to check the first input because we already know either all are None
    # or none are None
    skip_fields = {n for n in _feature_names if getattr(inputs[0], n) is None}
    batched_output = {
        n: torch.vstack([getattr(inp, n) for inp in inputs])
        for n in _feature_names
        if n not in skip_fields
    } | {"batch": output_batch_label}

    batched_output = ModelInput(**batched_output)
    return batched_output
