"""
Classes for describing the inputs that get passed to models. The goal is to formalize
the inputs that are expected by any :py:class:`mtenn.model.Model` subclass to better
unify the framework.
"""

from pydantic import (
    field_serializer,
    field_validator,
    model_validator,
    ConfigDict,
    BaseModel,
    Field,
)


class ModelInput(BaseModel):
    """
    Class defining an input to any :py:class:`mtenn.model.Model` subclass.
    """
