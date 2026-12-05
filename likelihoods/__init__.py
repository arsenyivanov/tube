from pathlib import Path
from typing import NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
SEED = 0
INF = float("inf")


class Bank(NamedTuple):
    name: str
    mode: str
    sampler: Optional[str] = None
    nfe: Optional[int] = None
    beta: Optional[float] = None
    n_traj: Optional[int] = None


class Model:
    family = None

    def __init__(self, name, dataset, data):
        self.name, self.dataset, self.data = name, dataset, data
        self.out = ROOT / "banks" / self.family / dataset / name
        self.path = None

    def load(self):
        raise NotImplementedError

    def banks(self, n_mc, types, nfes):
        raise NotImplementedError

    def collect(self, bank, X):
        raise NotImplementedError

    def native_elbo(self, gpus):
        pass
