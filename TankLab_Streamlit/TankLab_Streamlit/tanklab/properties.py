"""Ideal-gas properties with constant specific heats (evaluated near 300 K)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Gas:
    name: str
    R: float    # gas constant [J/kg-K]
    cp: float   # specific heat at constant pressure [J/kg-K]

    @property
    def cv(self) -> float:
        """cv = cp - R for an ideal gas [J/kg-K]."""
        return self.cp - self.R

    @property
    def k(self) -> float:
        """Specific heat ratio k = cp/cv [-]."""
        return self.cp / self.cv


GASES = {
    "air":    Gas("air",    R=287.0,  cp=1005.0),
    "helium": Gas("helium", R=2077.1, cp=5193.0),
    "co2":    Gas("co2",    R=188.9,  cp=846.0),
}


def gas_properties(name: str) -> Gas:
    """Return the Gas for 'air', 'helium' or 'co2'."""
    try:
        return GASES[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown gas '{name}'. Choose from {list(GASES)}.")
