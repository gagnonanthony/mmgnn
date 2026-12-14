"""Smoke tests for the ``igradient`` CLI entry point."""


def test_help_option(script_runner):
    ret = script_runner.run(["igradient", "--help"])
    assert ret.success


def test_help_mentions_dimensions(script_runner):
    ret = script_runner.run(["igradient", "--help"])
    assert ret.success
    assert "--dimensions" in ret.stdout
    assert "--ig_steps" in ret.stdout
