import copy
import numpy as np
from panda import Panda
from interception_physics import DT

def cap(vec, bound):
    return vec * min(1.0, bound / max(1e-15, float(np.linalg.norm(vec))))

class LiveMuJoCo:
    def __init__(self, q, dt=DT):
        self.plant = Panda(q, dt)
        self.q = q
        self.model = self.plant.model
        self.data = copy.copy(self.plant.initial)
        self.site, self.body = self.plant.site, self.plant.body
        self.origin = self.plant.origin
        self.balls, self.base = self.plant.balls, self.plant.base
        self.table, self.bracket, self.cup = self.plant.table, self.plant.bracket, self.plant.cup
        self.jac = np.zeros((6, self.model.nv))
        self.deriv = np.zeros_like(self.jac)
        self.mass = np.zeros((self.model.nv, self.model.nv))
        self.force = np.zeros(6)
