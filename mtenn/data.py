"""
Class for describing the inputs that get passed to models. The goal is to formalize
the inputs that are expected by any :py:class:`mtenn.model.Model` subclass to better
unify the framework.
"""
from collections import namedtuple

import torch

"""
namedtuple class that defines expected/available input across models. All data is
expected to be a ``torch.Tensor`` with shape (N, ...) for N nodes/edges:
 - ``node_features``/``edge_features``: features that serve as inputs to the model,
 these will be the inputs/outputs for each successive layer of the model
 - ``node_attributes``/``edge_attributes``: constant descriptors of nodes/edges, these
 don't change with model layers
 - ``position``: positions of each node
 - ``batch``: batch for each node
 - ``edge_index``: precomputed edges
 - ``ligand_index``: boolean index noting which nodes belong to the ligand (True) vs the
 protein (False)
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
]
ModelInput = namedtuple(
    "ModelInput", _feature_names, defaults=[None] * len(_feature_names)
)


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
