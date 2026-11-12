"""Smoke tests for the ``evaluate`` CLI entry point."""

import torch

from mmgnn.cli.evaluate import _pearson


def test_help_option(script_runner):
    ret = script_runner.run(["evaluate", "--help"])
    assert ret.success


def test_pearson_perfect_correlation():
    pred = torch.tensor([1.0, 2.0, 3.0, 4.0])
    target = torch.tensor([2.0, 4.0, 6.0, 8.0])
    assert _pearson(pred, target) == 1.0


def test_pearson_negative_correlation():
    pred = torch.tensor([1.0, 2.0, 3.0, 4.0])
    target = torch.tensor([8.0, 6.0, 4.0, 2.0])
    assert _pearson(pred, target) == -1.0


def test_pearson_constant_input_is_none():
    pred = torch.tensor([1.0, 1.0, 1.0])
    target = torch.tensor([0.0, 1.0, 2.0])
    assert _pearson(pred, target) is None


def test_pearson_fewer_than_two_finite_values_is_none():
    pred = torch.tensor([1.0, float("nan"), float("inf")])
    target = torch.tensor([2.0, 3.0, 4.0])
    assert _pearson(pred, target) is None
