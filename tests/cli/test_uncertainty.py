"""Smoke tests for the ``uncertainty`` CLI entry point."""


def test_help_option(script_runner):
    ret = script_runner.run(["uncertainty", "--help"])
    assert ret.success
