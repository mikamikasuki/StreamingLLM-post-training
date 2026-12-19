import numpy as np
DT = 0.001

def new_layouts(seed: int, count: int):
    rng = np.random.default_rng(seed)
    ranges = np.array(((-0.124, -0.101), (-0.377, -0.340), (0.106, 0.110),
                       (0.018, 0.021), (0.042, 0.046), (0.505, 0.514),
                       (0.039, 0.043), (0.022, 0.030)))
    for _ in range(count):
        x, y, d, e, b, fall, aperture, mass = np.round(rng.uniform(*ranges.T), 7)
        signs = rng.choice([-1, 1], 2)
        landings = np.array([
            (side * d + member * e * signs[group], member * b)
            for group, side in enumerate((-1, 1))
            for member in (-1, 1)
        ])
        velocities = np.round(rng.uniform(-0.036, 0.036, size=(4, 2)), 7)
        from panda import Layout
        yield Layout(x, y, landings, velocities, fall, aperture, mass)
