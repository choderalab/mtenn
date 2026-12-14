from copy import deepcopy

from e3nn.o3 import Irreps
import numpy as np
import pytest
import torch

from mtenn.combination import BoltzmannCombination, MeanCombination, MaxCombination
from mtenn.conversion_utils.e3nn import E3NN
from mtenn.data import ModelInput


@pytest.fixture()
def models_and_inputs():
    model_test = E3NN(
        irreps_in="10x0e",
        irreps_hidden="5x0e",
        irreps_out="1x0e",
        irreps_node_attr=None,
        irreps_edge_attr=Irreps.spherical_harmonics(1),
        layers=2,
        max_radius=4,
        number_of_basis=10,
        radial_layers=2,
        radial_neurons=16,
        num_neighbors=3,
        num_nodes=10,
    )
    model_ref = deepcopy(model_test)
    model_ref = E3NN.get_model(model_ref, strategy="complex")

    elem_list = torch.nn.functional.one_hot(torch.randint(10, size=(10,))).to(
        dtype=torch.float32
    )
    inp_list = [
        ModelInput(
            node_features=elem_list,
            position=torch.rand((10, 3), dtype=torch.float32) * 10,
            ligand_index=torch.zeros(10, dtype=bool),
        )
        for _ in range(5)
    ]
    target = torch.rand(1, dtype=torch.float32)
    target_pose = torch.randint(0, len(inp_list), ())
    loss_func_pred = torch.nn.MSELoss()
    loss_func_pose = torch.nn.CrossEntropyLoss()

    return (
        model_test,
        model_ref,
        inp_list,
        target,
        target_pose,
        loss_func_pred,
        loss_func_pose,
    )


def test_mean_combination(models_and_inputs):
    model_test, model_ref, inp_list, target, _, loss_func, _ = models_and_inputs

    # Ref calc
    pred_list = [model_ref(X)[0] for X in inp_list]
    pred_ref = torch.stack(pred_list).mean(axis=0)
    loss = loss_func(pred_ref, target)
    loss.backward()

    # Finish setting up GroupedModel
    model_test = E3NN.get_model(
        model_test, grouped=True, strategy="complex", combination=MeanCombination()
    )

    # Test GroupedModel
    pred_test, _ = model_test(inp_list)
    loss = loss_func(pred_test, target)
    loss.backward()

    # Compare
    ref_param_dict = dict(model_ref.named_parameters())
    assert all(
        np.allclose(p.grad, ref_param_dict[n].grad, atol=5e-7)
        for n, p in model_test.named_parameters()
    )


def test_max_combination(models_and_inputs):
    model_test, model_ref, inp_list, target, _, loss_func, _ = models_and_inputs

    # Ref calc
    pred_list = [model_ref(X)[0] for X in inp_list]
    pred = torch.logsumexp(torch.stack(pred_list), axis=0)
    loss = loss_func(pred, target)
    loss.backward()

    # Finish setting up GroupedModel
    model_test = E3NN.get_model(
        model_test,
        grouped=True,
        strategy="complex",
        combination=MaxCombination(negate_preds=False, pred_scale=1.0),
    )

    # Test GroupedModel
    pred, _ = model_test(inp_list)
    loss = loss_func(pred, target)
    loss.backward()

    # Compare
    ref_param_dict = dict(model_ref.named_parameters())
    assert all(
        np.allclose(p.grad, ref_param_dict[n].grad, atol=5e-7)
        for n, p in model_test.named_parameters()
    )


def test_boltzmann_combination(models_and_inputs):
    model_test, model_ref, inp_list, target, _, loss_func, _ = models_and_inputs

    # Ref calc
    pred_list = [model_ref(X)[0] for X in inp_list]
    adj_preds = -torch.stack(pred_list).flatten()
    Q = torch.logsumexp(adj_preds, dim=0)
    w = (adj_preds - Q).exp()
    pred = torch.dot(w, -adj_preds)

    loss = loss_func(pred, target)
    loss.backward()

    # Finish setting up GroupedModel
    model_test = E3NN.get_model(
        model_test, grouped=True, strategy="complex", combination=BoltzmannCombination()
    )

    # Test GroupedModel
    pred, _ = model_test(inp_list)
    loss = loss_func(pred, target)
    loss.backward()

    # Compare
    ref_param_dict = dict(model_ref.named_parameters())
    assert all(
        np.allclose(p.grad, ref_param_dict[n].grad, atol=5e-7)
        for n, p in model_test.named_parameters()
    )


def test_boltzmann_combination_multi_loss(models_and_inputs):
    (
        model_test,
        model_ref,
        inp_list,
        target,
        target_pose,
        loss_func_pred,
        loss_func_pose,
    ) = models_and_inputs

    # Ref calc
    pred_list = [model_ref(X)[0] for X in inp_list]
    adj_preds = -torch.stack(pred_list).flatten()
    Q = torch.logsumexp(adj_preds, dim=0)
    w = (adj_preds - Q).exp()
    pred = torch.dot(w, -adj_preds)

    pred_loss = loss_func_pred(pred, target)
    pose_loss = loss_func_pose(-adj_preds, target_pose)
    loss = 0.25 * pose_loss + 0.75 * pred_loss

    loss.backward()

    # Finish setting up GroupedModel
    model_test = E3NN.get_model(
        model_test, grouped=True, strategy="complex", combination=BoltzmannCombination()
    )

    # Test GroupedModel
    pred, preds_list = model_test(inp_list)
    pred_loss = loss_func_pred(pred, target)
    pose_loss = loss_func_pose(preds_list, target_pose)
    loss = 0.25 * pose_loss + 0.75 * pred_loss

    loss.backward()

    # Compare
    ref_param_dict = dict(model_ref.named_parameters())
    assert all(
        np.allclose(p.grad, ref_param_dict[n].grad, atol=5e-7)
        for n, p in model_test.named_parameters()
    )
