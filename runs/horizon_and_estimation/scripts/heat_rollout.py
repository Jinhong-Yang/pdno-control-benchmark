"""Full-grid finite-horizon control for the nonnegative heat benchmark."""
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import solve_banded


@dataclass
class HeatPlant:
    kappa: float
    decay: float
    bound: float
    gain_provider: object
    grid_size: int = 256

    def __post_init__(self):
        n = self.grid_size
        self.x = np.arange(1, n + 1, dtype=float) / (n + 1)
        self.basis = np.stack([np.exp(-0.5 * ((self.x - c) / 0.1) ** 2) for c in (0.3, 0.7)])
        self.r = self.kappa * 0.01 * (n + 1) ** 2
        self.c = self.decay * 0.01
        diagonal = 1.0 + 2 * self.r + self.c
        self.inverse = np.empty(n)
        self.inverse[0] = 1.0 / diagonal
        for j in range(1, n):
            self.inverse[j] = 1.0 / (diagonal - self.r ** 2 * self.inverse[j - 1])
        self.ab = np.zeros((3, n))
        self.ab[0, 1:] = self.ab[2, :-1] = -self.r
        self.ab[1] = diagonal
        self.gain, self.modal_forcing, self.rates = self.gain_provider(self.kappa, self.decay)
        self.modes = np.sin(np.pi * self.x[:, None] * np.arange(1, 8))
        projection = np.linalg.solve(self.modes.T @ self.modes + 1e-3 * np.eye(7), self.modes.T)
        self.feedback = np.ascontiguousarray(self.gain @ projection)
        self.forcing = np.ascontiguousarray(0.02 * self.basis)

    def goal_terms(self, field):
        coef = np.linalg.lstsq(self.modes, field, rcond=None)[0]
        steady = np.linalg.lstsq(self.modal_forcing, self.rates * coef, rcond=None)[0]
        return steady + self.gain @ coef, np.clip(steady, 0.0, 1.0)

    def scipy_step(self, field, action):
        rhs = (1.0 - 2.0 * self.r - self.c) * field + action @ self.forcing
        rhs[1:] += self.r * field[:-1]
        rhs[:-1] += self.r * field[1:]
        return solve_banded((1, 1), self.ab, rhs, check_finite=False)


@njit(cache=True, nogil=True)
def advance(q, out, u, r, c, inv, force):
    # Thomas solve, using precomputed inverse pivots of the Dirichlet CN matrix.
    last = q.size - 1
    diag = 1.0 - 2.0 * r - c
    out[0] = (diag*q[0] + r*q[1] + u[0]*force[0, 0] + u[1]*force[1, 0]) * inv[0]
    for j in range(1, last):
        rhs = diag*q[j] + r*(q[j-1] + q[j+1]) + u[0]*force[0, j] + u[1]*force[1, j]
        out[j] = (rhs + r*out[j-1]) * inv[j]
    out[last] = (diag*q[last] + r*(q[last-1] + out[last-1]) +
                 u[0]*force[0, last] + u[1]*force[1, last]) * inv[last]
    for j in range(last-1, -1, -1):
        out[j] += r * inv[j] * out[j+1]


@njit(cache=True, nogil=True)
def base_action(q, previous, intercept, feedback):
    a = intercept.copy()
    for i in range(2):
        a[i] -= np.dot(feedback[i], q)
        a[i] = min(max(a[i], max(0.0, previous[i] - 0.10)), min(1.0, previous[i] + 0.10))
    return a


@njit(cache=True, nogil=True)
def field_cost(q, goal, bound):
    tracking = 0.
    violation = 0.
    for j in range(q.size):
        tracking += (q[j] - goal[j]) ** 2
        if q[j] < 0.:
            violation += q[j] ** 2
        elif q[j] > bound:
            violation += (q[j] - bound) ** 2
    return tracking / q.size, 10.0 * violation / q.size


@njit(cache=True, nogil=True)
def planned_scores(initial, previous, commands, holds, horizon, remaining, tail,
                   goal, intercept, steady, reference_effort, extra_slew, bound, r, c,
                   inverse, force, feedback):
    """Each plan holds its command for 'holds' steps and follows feedback thereafter."""
    values = np.empty(len(holds))
    first = np.empty_like(commands)
    end = remaining if tail else horizon
    for candidate in range(len(holds)):
        # Saturation, hold and B0 frequently produce exactly identical plans.
        duplicate = -1
        for other in range(candidate):
            if (holds[other] == holds[candidate] and
                    (holds[candidate] == 0 or (commands[other, 0] == commands[candidate, 0]
                                               and commands[other, 1] == commands[candidate, 1]))):
                duplicate = other
                break
        if duplicate >= 0:
            values[candidate] = values[duplicate]
            first[candidate] = first[duplicate]
            continue
        q = initial.copy()
        nxt = np.empty_like(q)
        last = previous.copy()
        cost = 0.0
        for j in range(end):
            if j < holds[candidate]:
                u = commands[candidate]
            else:
                u = base_action(q, last, intercept, feedback)
            if j == 0:
                first[candidate] = u
            advance(q, nxt, u, r, c, inverse, force)
            tracking, penalty = field_cost(nxt, goal, bound)
            slew = (u[0] - last[0]) ** 2 + (u[1] - last[1]) ** 2
            if reference_effort and j < horizon:
                effort = (u[0] - steady[0]) ** 2 + (u[1] - steady[1]) ** 2
            else:
                effort = u[0] ** 2 + u[1] ** 2
            cost += tracking + penalty + 0.01 * effort + 0.05 * slew
            if j == 0:
                cost += extra_slew * slew
            last = u
            q, nxt = nxt, q
        values[candidate] = cost
    return values, first


def offsets(previous):
    grid = np.array([(v, w) for v in (-0.1, 0., 0.1) for w in (-0.1, 0., 0.1)])
    return np.clip(previous + grid, 0., 1.)


def plans(previous, nominal, horizon, use_feedback, omit_command, carry_action, carry_steps):
    command = list(offsets(previous))
    types = ["hold" if i == 4 else "offset" for i in range(9)]
    if not omit_command:
        command.append(nominal)
        types.append("command")
    holds = [horizon] * len(command)
    if use_feedback:
        command.append(previous)
        holds.append(0)
        types.append("feedback")
        if carry_steps >= 0:
            command.append(carry_action)
            holds.append(min(carry_steps, horizon))
            types.append("remainder")
    return np.ascontiguousarray(command), np.array(holds, dtype=np.int64), types


def cost_components(state, action, previous, goal, bound):
    tracking, violation = field_cost(state, goal, bound)
    return np.array([tracking, 0.01 * np.sum(action ** 2),
                     0.05 * np.sum((action - previous) ** 2), violation])


def action_class(action, nominal, previous, kind):
    if np.max(np.abs(action - nominal)) <= 1e-7:
        return 2
    if np.max(np.abs(action - previous)) <= 1e-7:
        return 1
    if np.any(np.max(np.abs(offsets(previous) - action), axis=1) <= 1e-7):
        return 0
    return 3 if kind == "feedback" else 4
