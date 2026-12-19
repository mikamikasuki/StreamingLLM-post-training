"""Deterministic, disjoint diamond layouts for confirmation 43."""
import random
from functools import lru_cache
import contract

BASE = 2**96
COUNT = 288
_original_layout = contract.layout
_original_new = None

def _candidate(seed):
    import numpy as np
    from panda import Layout
    r = random.Random(seed)
    x, y = r.uniform(-.124, -.101), r.uniform(-.377, -.340)
    a, b = r.uniform(.112, .130), r.uniform(.073, .091)
    theta = r.uniform(-.10, .10)
    import math
    c, s = math.cos(theta), math.sin(theta)
    # Neighboring target IDs lie on adjacent vertices of a diamond.
    vertices = ((-a, 0), (0, -b), (a, 0), (0, b))
    points = np.array([(c*u-s*v, s*u+c*v) for u,v in vertices])
    vel = np.array([[r.uniform(-.036, .036) for _ in range(2)] for _ in range(4)])
    return Layout(x, y, points, vel, r.uniform(.505,.514),
                  r.uniform(.039,.043), r.uniform(.022,.030))

@lru_cache(maxsize=1)
def _catalog():
    seen, result = set(), []
    for seed in range(BASE, BASE+COUNT):
        attempt = 0
        while True:
            q = _candidate(seed + attempt * 2**128)
            sig = tuple(tuple(round(float(v)*(1700 if i<2 else 300)) for v in p)
                        for i,p in enumerate(q.landings))
            if sig not in seen:
                seen.add(sig)
                result.append(q)
                break
            attempt += 1
    return result

@lru_cache(maxsize=COUNT)
def physical(seed):
    if not BASE <= seed < BASE + COUNT:
        raise ValueError("outside confirmation namespace")
    return _catalog()[seed-BASE]
@lru_cache(maxsize=COUNT)
def encoded(seed):
    return tuple(tuple(round(float(v)*(1700 if i<2 else 300)) for v in p)
                 for i,p in enumerate(physical(seed).landings))

def install():
    """Install prompt and simulator layout dispatch; retain legacy behavior."""
    global _original_new
    import interception_physics
    if _original_new is not None:
        return
    _original_new = interception_physics.new_layouts
    def dispatch(seed, count):
        if BASE <= seed < BASE + COUNT:
            if count != 1:
                raise ValueError("confirmation layouts require count=1")
            yield physical(seed)
        else:
            yield from _original_new(seed, count)
    def layout(seed):
        return encoded(seed) if BASE <= seed < BASE + COUNT else _original_layout(seed)
    interception_physics.new_layouts = dispatch
    contract.layout = layout
