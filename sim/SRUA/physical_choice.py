"""Panda environment for the physical controller."""
from __future__ import annotations

import argparse
import copy
import json
import itertools
import hashlib
from pathlib import Path

import numpy as np

from SRUA.paced_mujoco import ReachingPlant
from SRUA.live_mujoco import cap
from interception_physics import new_layouts

DT = 0.005
PRIOR = np.array([0.6, 0.4])


class ChoiceWorld:
    def __init__(self, q, speed, acceleration, geometry="symmetric", menu="two"):
        self.plant = ReachingPlant(q, DT)
        self.targets = q.landings.copy() if menu == "four" else q.landings.reshape(2, 2, 2).mean(axis=1)
        if geometry == "asymmetric":
            scale = [[1.7], [1.7], [0.3], [0.3]] if menu == "four" else [[1.7], [0.3]]
            self.targets = self.targets * np.array(scale)
        self.initial_goal = self.targets[:2].mean(axis=0) if menu == "four" else self.targets[0]
        self.pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.speed = speed
        self.acceleration = acceleration

    def step(self, goal):
        delta = goal - self.pos
        desired = cap(delta / DT, min(self.speed, 0.99 * np.sqrt(8.30 * float(np.linalg.norm(delta)))))
        dv = cap(desired - self.vel, DT * self.acceleration)
        point = self.plant.step(self.pos, self.vel, dv / DT)
        self.vel += dv
        self.pos += DT * self.vel
        return point
