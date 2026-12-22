import hashlib

import numpy as np

DEV_SEEDS: tuple[int, ...] = tuple(range(1_000))
HELDOUT_SEEDS: tuple[int, ...] = tuple(range(100_000, 101_000))
STREAM_VERSION: int = 2
_INTEGER_LIMIT: int = 2**256


def stream_rng(episode_seed: int, component: str, tick: int | None = None) -> np.random.Generator:
    if type(episode_seed) is not int:
        raise TypeError("episode_seed must be a plain int")
    if type(component) is not str:
        raise TypeError("component must be a str")
    if tick is not None and type(tick) is not int:
        raise TypeError("tick must be None or a plain int")
    if episode_seed < 0:
        raise ValueError("episode_seed must be non-negative")
    if episode_seed >= _INTEGER_LIMIT:
        raise ValueError("episode_seed must be below 2**256")
    if component == "":
        raise ValueError("component must not be empty")
    if tick is not None and tick < 0:
        raise ValueError("tick must be non-negative")
    if tick is not None and tick >= _INTEGER_LIMIT:
        raise ValueError("tick must be below 2**256")
    name_bytes = component.encode("utf-8")
    header = f"{STREAM_VERSION}/{episode_seed}/{len(name_bytes)}/".encode("ascii")
    tick_part = b"/-" if tick is None else f"/{tick}".encode("ascii")
    key = header + name_bytes + tick_part
    entropy = int.from_bytes(hashlib.sha256(key).digest(), "big")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
