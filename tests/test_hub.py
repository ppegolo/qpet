"""Auxiliary basis of the released model families, without the network."""

import pytest

from qpet import _hub


class _Metadata:
    def __init__(self, extra):
        self.extra = extra


class _Model:
    def __init__(self, extra=None):
        self._extra = extra or {}

    def metadata(self):
        return _Metadata(self._extra)


@pytest.mark.parametrize(
    "name, basis",
    [
        ("pet-rho-omol", "def2-universal-jfit"),
        ("pet-rho-omol-nospin", "def2-universal-jfit"),
        ("pet-rho-scfbench", "def2-universal-jfit"),
        ("pet-rho-scfbench-etb", "etb:def2-svp:2.0"),
    ],
)
def test_family_basis(name, basis):
    assert _hub.aux_basis(name, _Model()) == basis


def test_metadata_first():
    model = _Model({"aux_basis": "etb:def2-svp:2.0"})
    assert _hub.aux_basis("pet-rho-omol", model) == "etb:def2-svp:2.0"


def test_unknown():
    with pytest.raises(ValueError, match="unknown"):
        _hub.aux_basis("pet-other", _Model())
