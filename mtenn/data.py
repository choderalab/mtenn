"""
Classes for describing the inputs that get passed to models. The goal is to formalize
the inputs that are expected by any :py:class:`mtenn.model.Model` subclass to better
unify the framework.
"""
from collections import namedtuple

# from pydantic import (
#     field_serializer,
#     field_validator,
#     model_validator,
#     ConfigDict,
#     BaseModel,
#     Field,
# )


# class ModelInput(BaseModel):
#     """
#     Class defining an input to any :py:class:`mtenn.model.Model` subclass.
#     """

"""
namedtuple class that defines expected/available input across models. All data is
expected to be a ``torch.Tensor``:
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
