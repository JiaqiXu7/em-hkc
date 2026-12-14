"""Shared solution record, sparse scatter matrix and infinity norm."""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


def inf(x):
    return float(np.max(np.abs(x), initial=0))


def scatter(ids, values, n):
    return sp.coo_matrix((values, (ids, np.arange(len(ids)))), shape=(n, len(ids))).tocsc()


@dataclass
class Solution:
    x: np.ndarray
    lam: np.ndarray
    status: str
    metrics: dict
    history: list = field(default_factory=list)
    K: object = None
    factor: object = None
    context: dict = field(default_factory=dict)
    tag: object = None
