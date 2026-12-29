"""Keep the source declaration and installed public package version aligned."""
import ast
from importlib import metadata
from pathlib import Path
import tomllib

import pytest
import qianzhi_harness


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "qianzhi_harness" / "__init__.py"


def declared_version():
    with (ROOT / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def test_source_and_public_version_match_project():
    assignment, = (
        item for item in ast.parse(SOURCE.read_text(encoding="utf-8")).body
        if isinstance(item, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in item.targets)
    )
    assert ast.literal_eval(assignment.value) == declared_version()
    assert qianzhi_harness.__version__ == declared_version()


def test_installed_public_version_matches_distribution():
    # A deliberate PYTHONPATH=src run may coexist with an unrelated installed
    # wheel. Do not accidentally compare the selected source with that wheel.
    # CI installs the package before pytest and therefore executes this test.
    if Path(qianzhi_harness.__file__).resolve() == SOURCE.resolve():
        pytest.skip("source checkout selected; distribution check requires installed SDK")
    assert metadata.version("qianzhi-harness") == qianzhi_harness.__version__ == declared_version()
