import mujoco as mj
import numpy as np
from SRUA.live_mujoco import LiveMuJoCo
from interception_physics import DT

class ReachingPlant:
    def __init__(self, q, dt=DT):
        self.plant = LiveMuJoCo(q, dt)
        p = self.plant
        # The target markers are fixed for this reaching task. The unused
        # interception balls are held by gravity compensation and do not collide.
        p.model.geom_contype[p.balls] = 0
        p.model.geom_conaffinity[p.balls] = 0
        p.data.qvel[9:] = 0
        for i in range(4):
            p.data.qfrc_applied[9 + 6 * i + 2] = q.mass * 9.81
        self.p = p
        self.max_torque = 0.0

    def step(self, pos, vel, acc):
        p = self.p
        m, d = p.model, p.data
        mj.mj_step1(m, d)
        point = d.site_xpos[p.site].copy()
        R = d.site_xmat[p.site].reshape(3, 3)
        mj.mj_jacSite(m, d, p.jac[:3], p.jac[3:], p.site)
        mj.mj_jacDot(m, d, p.deriv[:3], p.deriv[3:], point, p.body)
        mj.mj_fullM(m, p.mass, d.qM)
        delta = p.origin - point
        delta[:2] += pos
        rotation = 0.5 * np.array([R[1, 2]-R[2, 1], R[2, 0]-R[0, 2], R[0, 1]-R[1, 0]])
        error = p.jac @ d.qvel
        error[:2] -= vel
        target = np.empty(6)
        target[:3] = delta * 4900
        target[3:] = rotation * 3600
        target[:2] += acc
        J = p.jac[:, :7]
        damping = -7 * d.qvel[:7]
        rhs = target - 132 * error - p.deriv @ d.qvel - J @ damping
        solution = damping + J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 1e-6, rhs)
        torque = p.mass[:7, :7] @ solution + d.qfrc_bias[:7] - d.qfrc_passive[:7]
        d.ctrl[:7] = torque
        self.max_torque = max(self.max_torque, float(np.abs(torque).max()))
        mj.mj_step2(m, d)
        return point
