"""Separate agent, training-environment and evaluation RNG streams."""

import numpy as np


def make_rngs(seed):
    streams = np.random.SeedSequence(int(seed)).spawn(3)
    return {
        "agent": np.random.default_rng(streams[0]),
        "train": np.random.default_rng(streams[1]),
        "eval": np.random.default_rng(streams[2]),
    }
