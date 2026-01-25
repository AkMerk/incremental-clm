"""Modules for generating molecular fingerprints."""

from __future__ import annotations

from ift.external.chem_tools.external.map4 import MAP4Calculator
from ift.external.chem_tools.fingerprints.blockwise import blockwise_array
from ift.external.chem_tools.fingerprints.rdkit import (
    AtomPairGenerator,
    AtomPairNumpyGenerator,
    MorganGenerator,
    MorganNumpyGenerator,
)
from ift.external.chem_tools.fingerprints.utils import (
    FingerprintGenerator,
    GenericRDKitGenerator,
    GenericRDKitNumpyGenerator,
    convert_bv_to_np,
    convert_np_to_bv,
)

__all__ = [
    "AtomPairGenerator",
    "AtomPairNumpyGenerator",
    "FingerprintGenerator",
    "GenericRDKitGenerator",
    "GenericRDKitNumpyGenerator",
    "MAP4Calculator",
    "MorganGenerator",
    "MorganNumpyGenerator",
    "blockwise_array",
    "convert_bv_to_np",
    "convert_np_to_bv",
]
