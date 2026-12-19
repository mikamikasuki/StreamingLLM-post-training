"""Independent 1x Panda actuator and sensor clock for duplex control policies."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from numbers import Integral
from threading import Event, Lock, Thread
import time

import numpy as np

DT_MS = 5
TICK_NS = DT_MS * 1_000_000
WARMUP_STEPS = 24
SETTLE_STEPS = 10
REACH_M = 0.02


@dataclass(frozen=True)
class Commit:
    index: int
    decision_id: object
    submitted_ns: int


class CostWall:
    """Run the actuator independently. Recovery returns the empty actuator command toward neutral until clearance."""

    def __init__(self, row, events, target):
        from SRUA.physical_choice import ChoiceWorld, DT
        from interception_physics import new_layouts

        if not math.isclose(DT * 1e3, DT_MS):
            raise RuntimeError("Panda integrator and wall tick disagree")
        deadline_ms = float(row["deadline_ms"])
        if not math.isfinite(deadline_ms) or deadline_ms < SETTLE_STEPS * DT_MS or deadline_ms % DT_MS != 0:
            raise ValueError("deadline_ms must be a 5 ms multiple with room for the settle window")
        if not self._legal_target(target):
            raise ValueError("hidden target must be a legal integer address")
        layout_index = int(row["layout_index"])
        if layout_index < 0 or layout_index != row["layout_index"]:
            raise ValueError("layout_index must be a nonnegative integer")
        layout = next(layout for i, layout in enumerate(new_layouts(int(row["seed"]), layout_index + 1))
                      if i == layout_index)
        speed = float(row["speed"])
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        self._world = ChoiceWorld(layout, speed, 4.15, "asymmetric", "four")
        for _ in range(WARMUP_STEPS):
            self._world.step(self._world.targets[0])
        for key, value in (("targets", self._world.targets), ("position", self._world.pos),
                           ("velocity", self._world.vel)):
            supplied = np.asarray(row[key], dtype=float)
            if supplied.shape != value.shape or not np.allclose(supplied, value, rtol=0, atol=5.1e-6):
                raise ValueError(f"row {key} disagrees with the regenerated Panda world")
        scheduled = []
        for order, event in enumerate(events):
            due_ms = float(event["due_ms"])
            if not math.isfinite(due_ms) or due_ms < 0:
                raise ValueError("sensor due_ms must be finite and nonnegative")
            fields = {key: event[key] for key in ("kind", "index", "version")}
            detached = json.loads(json.dumps(fields, allow_nan=False))
            scheduled.append((round(due_ms * 1e6), order, {"due_ms": due_ms, **detached}))
        self._schedule = sorted(scheduled)
        self._target = int(target)
        self._deadline_ms = deadline_ms
        self._ticks = int(deadline_ms // DT_MS)
        self._ready = Event()
        self._lock = Lock()
        self._available = deque()
        self._origin_ns = None
        self._terminal_ns = None
        self._error = None
        self._commit = None
        self._application = None
        self._attempts = []
        self._events = []
        self._reads = []
        self._trajectory = []
        self.recoveries=[]
        self.release=None
        self.settled=0
        self._thread = Thread(target=self._run, name="duplex-panda-1x", daemon=True)

    @staticmethod
    def _legal_target(index):
        return isinstance(index, Integral) and not isinstance(index, bool) and 0 <= index < 4

    def start(self):
        """Start the physical clock after warmup has completed."""
        self._thread.start()
        self._ready.wait()
        return self

    def _require_start(self):
        if self._origin_ns is None:
            raise RuntimeError("start the wall before interacting with it")

    def _relative_ms(self, absolute_ns):
        return (absolute_ns - self._origin_ns) / 1e6

    def elapsed_ms(self):
        self._require_start()
        return self._relative_ms(time.perf_counter_ns())

    def drain(self):
        """Return all arrived events in arrival order and log when they were read."""
        self._require_start()
        with self._lock:
            read_ns = time.perf_counter_ns()
            available = list(self._available)
            self._available.clear()
            self._reads.extend({"sequence": sequence, "read_ns": read_ns,
                                "read_ms": self._relative_ms(read_ns)}
                               for sequence, _ in available)
        return [event.copy() for _, event in available]

    def commit(self, index, decision_id):
        """Submit the single allowed final target action. Return whether it was queued."""
        self._require_start()
        identifier = json.loads(json.dumps(decision_id, allow_nan=False))
        with self._lock:
            now = time.perf_counter_ns()
            submitted = self._relative_ms(now)
            if not self._legal_target(index):
                reason = "illegal_target"
            elif self._commit is not None:
                reason = "already_committed"
            elif submitted >= self._deadline_ms:
                reason = "deadline_passed"
            elif self._error is not None:
                reason = "plant_error"
            else:
                reason = "queued"
                self._commit = Commit(int(index), identifier, now)
            logged_index = int(index) if isinstance(index, Integral) else None
            self._attempts.append({"decision_id": identifier, "index": logged_index,
                                   "submitted_ns": now, "submitted_ms": submitted, "result": reason})
        return reason == "queued"

    @staticmethod
    def _wait_until(due_ns):
        delay_ns = due_ns - time.perf_counter_ns()
        if delay_ns > 0:
            time.sleep(delay_ns / 1e9)

    def _publish(self, event, sequence):
        with self._lock:
            now = time.perf_counter_ns()
            arrived = {**event, "actual_ms": self._relative_ms(now)}
            self._events.append({**arrived, "sequence": sequence, "actual_ns": now})
            self._available.append((sequence, arrived))

    def retract(self,duration):
        with self._lock:
            assert self._commit is None
            t=self.elapsed_ms()
            self.recoveries.append((t,t+duration))
            return t+duration

    def _run(self):
        try:
            self._origin_ns = time.perf_counter_ns()
            self._ready.set()
            world = self._world
            goal = world.initial_goal.copy()
            tick = event_cursor = 0
            previous_point = None
            while tick < self._ticks or event_cursor < len(self._schedule):
                tick_relative = tick * TICK_NS
                if event_cursor < len(self._schedule):
                    event_relative, sequence, event = self._schedule[event_cursor]
                    if event_relative <= min(tick_relative, self._ticks * TICK_NS):
                        self._wait_until(self._origin_ns + event_relative)
                        self._publish(event, sequence)
                        event_cursor += 1
                        continue
                if tick >= self._ticks:
                    break
                due = self._origin_ns + tick_relative
                self._wait_until(due)
                step_start = time.perf_counter_ns()
                if self._application is None:
                    with self._lock:
                        command = self._commit
                        now = time.perf_counter_ns()
                        if command and command.submitted_ns <= due and self._relative_ms(now) < self._deadline_ms:
                            goal = world.targets[command.index].copy()
                            self._application = {
                                "tick": tick, "physical_ms": tick * DT_MS,
                                "actual_ns": now, "actual_ms": self._relative_ms(now),
                                "index": command.index, "decision_id": command.decision_id,
                                "goal_m": goal.tolist(),
                                "pre_step_command_position_m": world.pos.tolist(),
                                "pre_step_command_velocity_m_s": world.vel.tolist(),
                            }
                if self._application is None:
                    active=bool(self.recoveries and self._relative_ms(step_start)<self.recoveries[-1][1])
                    goal=np.zeros(2) if active else world.initial_goal.copy()
                site = world.step(goal)
                if self._application is not None and self.release is None:
                    local=site[:2]-world.plant.p.origin[:2]
                    distance=float(np.linalg.norm(local-goal))
                    self.settled=self.settled+1 if distance<REACH_M else 0
                    if self.settled>=SETTLE_STEPS:
                        t=self.elapsed_ms()
                        self.release=dict(t_ms=t,landing_ms=t+1000*math.sqrt(2*.02/9.81),xy=local.tolist(),bin=self._application['index'])
                done = time.perf_counter_ns()
                self._trajectory.append({
                    "tick": tick, "physical_ms": tick * DT_MS, "scheduled_ns": due,
                    "step_start_ns": step_start, "step_done_ns": done,
                    "step_start_ms": self._relative_ms(step_start),
                    "site_xyz_m": site.tolist(), "command_position_m": world.pos.tolist(),
                    "command_velocity_m_s": world.vel.tolist(), "goal_m": goal.tolist(),
                    "qpos": world.plant.p.data.qpos[:7].tolist(),
                    "site_step_distance_m": (None if previous_point is None else
                                             float(np.linalg.norm(site[:2] - previous_point[:2]))),
                    "target_committed": self._application is not None,
                })
                previous_point = site
                tick += 1
            self._wait_until(self._origin_ns + self._ticks * TICK_NS)
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
        finally:
            self._terminal_ns = time.perf_counter_ns()
            self._ready.set()

    def finish(self):
        """Join the physical loop and return the terminal score and raw causal trace."""
        self._require_start()
        self._thread.join()
        with self._lock:
            attempts = self._attempts.copy()
            reads = self._reads.copy()
        max_distance = None
        if len(self._trajectory) == self._ticks:
            goal = self._world.plant.p.origin[:2] + self._world.targets[self._target]
            points = np.asarray([item["site_xyz_m"][:2] for item in self._trajectory[-SETTLE_STEPS:]])
            max_distance = float(np.linalg.norm(points - goal, axis=1).max())
        if self._error is not None:
            outcome = "plant_error"
        elif self._application is None:
            outcome = "commit_not_applied" if self._commit else "no_commit"
        elif max_distance is None or max_distance >= REACH_M:
            outcome = "terminal_distance"
        else:
            outcome = "success"
        max_lag = max(((item["step_start_ns"] - item["scheduled_ns"]) / 1e6
                       for item in self._trajectory), default=None)
        application = self._application
        return {
            "success": outcome == "success", "outcome": outcome,
            "timed_out": outcome in {"no_commit", "commit_not_applied"},
            "hidden_target_for_audit": self._target, "settle_max_distance_m": max_distance,
            "commit": {
                "attempts": attempts, "application": application,
                "submit_to_apply_ms": (application["actual_ms"] - self._relative_ms(self._commit.submitted_ns)
                                       if application is not None else None),
            },
            "events": self._events.copy(), "event_reads": reads,
            "undelivered_events": [event.copy() for _, _, event in self._schedule[len(self._events):]],
            "trajectory": self._trajectory.copy(),
            "recoveries":self.recoveries, "payload":self.release,
            "clock": {
                "mode": "1x_wall", "start_ns": self._origin_ns, "terminal_ns": self._terminal_ns,
                "terminal_actual_ms": self._relative_ms(self._terminal_ns), "deadline_ms": self._deadline_ms,
                "expected_ticks": self._ticks, "completed_ticks": len(self._trajectory), "dt_ms": DT_MS,
                "max_tick_start_lag_ms": max_lag, "settle_ticks": SETTLE_STEPS,
            },
            "error": self._error,
        }
