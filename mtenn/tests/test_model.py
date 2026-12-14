import pytest
import torch

from mtenn.data import ModelInput
from mtenn.model import GroupedModel, LigandOnlyModel, Model
from mtenn.representation import Representation
from mtenn.strategy import Strategy
from mtenn.readout import Readout


@pytest.fixture
def toy_model_setup():
    """
    Simple modules that don't do much so we can check that the right stuff is
    happening internally.
    """

    class ToyRepresentation(Representation):
        """
        Wrapper for torch.nn.Identity so we can handle dict unpacking.
        """

        def __init__(self):
            super().__init__()

        def forward(self, data):
            return ModelInput(node_features=torch.nn.Identity()(data.node_features))

    class ToyStrategy(Strategy):
        """
        Just take the sum of each representation.
        """

        def __init__(self):
            super().__init__()

        def forward(self, comp, *parts):
            return comp.node_features.sum() - sum(
                [p.node_features.sum() for p in parts]
            )

    class ToyReadout(Readout):
        """
        Toy Readout for testing. Just add 5 since results before this should be 0.
        """

        def __init__(self):
            super().__init__()

        def forward(self, val):
            return val + 5

    return {
        "representation": ToyRepresentation(),
        "strategy": ToyStrategy(),
        "readout": ToyReadout(),
    }


@pytest.fixture
def toy_grouped_model_setup(toy_model_setup):
    """
    Simple modules that don't do much so we can check that the right stuff is
    happening internally.
    """

    # Not actually subclassing Combination here bc the real thing is a bit more complex
    #  than what we need for testing the GroupedModel class
    class ToyCombination(torch.nn.Module):
        """
        Just take the mean of all inputs.
        """

        def __init__(self):
            super().__init__()

        def forward(self, preds):
            return torch.stack(preds).mean(axis=None)

    toy_model_setup["combination"] = ToyCombination()

    toy_model_setup["pred_readout"] = toy_model_setup["readout"]
    toy_model_setup["comb_readout"] = toy_model_setup["readout"]
    del toy_model_setup["readout"]

    return toy_model_setup


@pytest.fixture
def toy_inputs():
    """
    Small toy inputs so we can test the different functionalities of the Model classes.
    The actual testing for the real Representation/Strategy/Readouts should all be done
    in their respective test files.
    """

    # Match dtype with defaults for torch models
    complex_pose = ModelInput(
        node_features=torch.arange(10, dtype=torch.float32),
        ligand_index=torch.tensor([False] * 7 + [True] * 3),
    )
    prot_pose = ModelInput(
        node_features=torch.arange(7, dtype=torch.float32),
        ligand_index=torch.tensor([False] * 7),
    )
    lig_pose = ModelInput(
        node_features=torch.arange(7, 10, dtype=torch.float32),
        ligand_index=torch.tensor([True] * 3),
    )
    target = torch.tensor(0, dtype=torch.float32)

    return (complex_pose, prot_pose, lig_pose, target)


@pytest.fixture
def toy_inputs_batched():
    """
    Small toy inputs so we can test the different functionalities of the Model classes.
    The actual testing for the real Representation/Strategy/Readouts should all be done
    in their respective test files.
    """

    # Match dtype with defaults for torch models
    complex_pose = ModelInput(
        node_features=torch.arange(10, dtype=torch.float32),
        ligand_index=torch.tensor([False] * 7 + [True] * 3),
        batch=torch.tensor([0, 0, 1, 1, 2, 2, 2, 0, 1, 2]),
    )
    prot_pose = ModelInput(
        node_features=torch.arange(7, dtype=torch.float32),
        ligand_index=torch.tensor([False] * 7),
        batch=torch.tensor([0, 0, 1, 1, 2, 2, 2]),
    )
    lig_pose = ModelInput(
        node_features=torch.arange(7, 10, dtype=torch.float32),
        ligand_index=torch.tensor([True] * 3),
        batch=torch.tensor([0, 1, 2]),
    )
    target = torch.zeros((3,), dtype=torch.float32)

    return (complex_pose, prot_pose, lig_pose, target)


def test_model_split_part(toy_inputs):
    complex_pose, prot_pose, lig_pose, _ = toy_inputs

    prot_split, lig_split = Model._split_parts(complex_pose)
    assert (prot_pose.node_features == prot_split.node_features).all()
    assert (lig_pose.node_features == lig_split.node_features).all()


def test_cant_split_without_lig():
    with pytest.raises(RuntimeError):
        Model._split_parts(ModelInput())


def test_model_building(toy_model_setup):
    _ = Model(**toy_model_setup)


def test_model_get_representation(toy_model_setup, toy_inputs):
    model = Model(**toy_model_setup)
    for inp in toy_inputs[:-1]:
        assert (model.get_representation(inp).node_features == inp.node_features).all()


def test_model_forward_explicit_parts(toy_model_setup, toy_inputs):
    *toy_inputs, target = toy_inputs

    model = Model(**toy_model_setup)

    pred = model(*toy_inputs)  # complex, protein, lig
    # target = toy_inputs[0].node_features.sum() - (
    #     toy_inputs[1].node_features.sum() + toy_inputs[2].node_features.sum()
    # )

    assert pred[0] == target + 5
    assert pred[1] == [target]


def test_model_forward_explicit_parts_batched(toy_model_setup, toy_inputs_batched):
    *toy_inputs_batched, target = toy_inputs_batched

    model = Model(**toy_model_setup)

    pred = model(*toy_inputs_batched)  # complex, protein, lig
    # target = toy_inputs_batched[0].node_features.sum() - (
    #     toy_inputs_batched[1].node_features.sum()
    #     + toy_inputs_batched[2].node_features.sum()
    # )

    assert torch.all(pred[0] == target + 5, dim=None)

    assert isinstance(pred[1], list)
    assert len(pred[1]) == 1
    assert torch.all(pred[1][0] == target, dim=None)


def test_model_forward_auto_splitting(toy_model_setup, toy_inputs):
    model = Model(**toy_model_setup)

    pred = model(toy_inputs[0])  # just complex
    # target = toy_inputs[0].node_features.sum() - (
    #     toy_inputs[1].node_features.sum() + toy_inputs[2].node_features.sum()
    # )
    target = toy_inputs[-1]

    assert pred[0] == target + 5
    assert pred[1] == [target]  # this is pre-Readout


def test_model_forward_auto_splitting_batched(toy_model_setup, toy_inputs_batched):
    model = Model(**toy_model_setup)

    pred = model(toy_inputs_batched[0])  # just complex
    # target = toy_inputs_batched[0].node_features.sum() - (
    #     toy_inputs_batched[1].node_features.sum()
    #     + toy_inputs_batched[2].node_features.sum()
    # )
    target = toy_inputs_batched[-1]

    assert torch.all(pred[0] == target + 5, dim=None)

    assert isinstance(pred[1], list)
    assert len(pred[1]) == 1
    assert torch.all(pred[1][0] == target, dim=None)  # this is pre-Readout


def test_model_forward_no_readout(toy_model_setup, toy_inputs):
    model = Model(
        representation=toy_model_setup["representation"],
        strategy=toy_model_setup["strategy"],
    )

    pred = model(toy_inputs[0])  # just complex
    # target = toy_inputs[0].node_features.sum() - (
    #     toy_inputs[1].node_features.sum() + toy_inputs[2].node_features.sum()
    # )
    target = toy_inputs[-1]

    assert pred[0] == target
    assert pred[1] == [target]


def test_batched_preds_shape_explicit_parts(toy_model_setup, toy_inputs_batched):
    model = Model(**toy_model_setup)

    pred = model(*toy_inputs_batched[:-1])  # complex, protein, lig
    assert pred[0].shape == (3,)


def test_batched_preds_shape_auto_splitting(toy_model_setup, toy_inputs_batched):
    model = Model(**toy_model_setup)

    pred = model(toy_inputs_batched[0])  # just complex
    assert pred[0].shape == (3,)


def test_grouped_model_building(toy_grouped_model_setup):
    model = GroupedModel(**toy_grouped_model_setup)

    assert model.readout == toy_grouped_model_setup["pred_readout"]


# This will take some reworking bc the GroupedModel calls `backward` internally, so the
#  parts all need to be differentiable
@pytest.mark.xfail
def test_grouped_model_forward(toy_grouped_model_setup, toy_inputs):
    model = GroupedModel(**toy_grouped_model_setup)

    # Pass list of the same thing 3 times
    pred = model([toy_inputs[0]] * 3)

    # Each individual pose should return this, which should also then be the mean
    target = (
        toy_inputs[0].node_features.sum()
        - (toy_inputs[1].node_features.sum() + toy_inputs[2].node_features.sum())
        + 5
    )

    assert pred[0] == target + 5
    assert pred[1] == [target] * 3


def test_lig_only_model_building(toy_model_setup):
    _ = LigandOnlyModel(
        model=torch.nn.Sequential(
            toy_model_setup["representation"], toy_model_setup["strategy"]
        ),
    )

    _ = LigandOnlyModel(
        model=torch.nn.Sequential(
            toy_model_setup["representation"], toy_model_setup["strategy"]
        ),
        readout=toy_model_setup["readout"],
    )

    _ = LigandOnlyModel(
        model=torch.nn.Sequential(
            toy_model_setup["representation"], toy_model_setup["strategy"]
        ),
        readout=toy_model_setup["readout"],
        fix_device=True,
    )


def test_lig_only_model_forward(toy_model_setup, toy_inputs):
    model = LigandOnlyModel(
        model=torch.nn.Sequential(
            toy_model_setup["representation"], toy_model_setup["strategy"]
        ),
        readout=toy_model_setup["readout"],
    )

    pred = model(toy_inputs[0])

    target = toy_inputs[0].node_features.sum()

    assert pred[0] == target + 5
    assert pred[1] == [target]  # this is pre-Readout


def test_lig_only_model_forward_no_readout(toy_model_setup, toy_inputs):
    model = LigandOnlyModel(
        model=torch.nn.Sequential(
            toy_model_setup["representation"], toy_model_setup["strategy"]
        ),
    )

    pred = model(toy_inputs[0])

    target = toy_inputs[0].node_features.sum()

    assert pred[0] == target
    assert pred[1] == [target]  # this is pre-Readout
