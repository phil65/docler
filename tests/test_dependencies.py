"""Packages that code imports but no other package of the same extra brings in."""

from importlib.metadata import requires


def test_yaml_and_multipart_are_declared():
    declared = [line.replace(" ", "") for line in requires("docler") or []]
    # `Document` loads and exports front matter with the core install.
    assert "pyyaml" in declared
    # FastAPI refuses to set up the upload endpoints without python-multipart.
    assert any(d.startswith("python-multipart;extra==") and "server" in d for d in declared)
