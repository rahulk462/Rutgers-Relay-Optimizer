"""Optimize every relay at a meet together.

Solving relays one at a time can put the same runner in two relays that overlap, or in more
relays than the coach allows. Here all relays are solved at once as an integer program:

    x(r, i, j) = 1 if runner i runs leg j of relay r

    minimize    sum of c_r(i, j) * x(r, i, j)            (total predicted time, all relays)
    subject to  every leg of every relay gets exactly one runner
                a runner runs at most one leg of a relay
                a runner is in at most one relay of each overlapping pair
                a runner is in at most ``max_relays[runner]`` relays

The program is solved with ``scipy.optimize.milp`` (the HiGHS solver), which ships with scipy
and so also runs in the browser build of the app. PuLP and OR-Tools don't run under Pyodide.

The next fastest meet plans come from re-solving with a cut that forbids each plan already
found. :func:`brute_force_meet` searches every combination of per-relay lineups and is used to
check the integer program in the tests.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from solver import InfeasibleError, Lineup, brute_force, constrained_matrix, hungarian
from times import CostMatrix

TOL = 1e-6


@dataclass(frozen=True)
class MeetPlan:
    lineups: dict[str, Lineup]  # relay key -> lineup

    @property
    def total(self) -> float:
        return float(sum(l.total for l in self.lineups.values()))

    def relays_of(self, runner: str) -> list[str]:
        """Relay keys this runner is in, in meet order."""
        return [key for key, l in self.lineups.items() if runner in l.runners]

    def key(self) -> tuple:
        return tuple((k, l.runners) for k, l in self.lineups.items())


@dataclass
class MeetResult:
    best: MeetPlan
    alternatives: list[MeetPlan]  # next fastest plans, best first, excluding ``best``
    independent: dict[str, Lineup]  # each relay's own best, ignoring overlaps and limits

    def ranked(self) -> list[MeetPlan]:
        return [self.best, *self.alternatives]

    @property
    def independent_total(self) -> float:
        return float(sum(l.total for l in self.independent.values()))

    @property
    def constraint_cost(self) -> float:
        """Seconds the overlaps and event limits cost versus solving each relay on its own."""
        return self.best.total - self.independent_total


# ---------------------------------------------------------------- inputs


@dataclass
class _Problem:
    relays: list[str]
    costs: dict[str, CostMatrix]
    matrices: dict[str, np.ndarray]  # constraints applied as infinite costs
    runners: list[str]
    overlaps: list[tuple[str, str]]
    limits: dict[str, int]  # runner -> max relays (only runners that have a limit)


def _prepare(costs, overlaps, max_relays, default_max_relays, locks, exclusions) -> _Problem:
    if not costs:
        raise ValueError("Pick at least one relay")
    relays = list(costs)
    locks = locks or {}
    exclusions = exclusions or {}
    for name, given in (("locks", locks), ("exclusions", exclusions)):
        unknown = set(given) - set(relays)
        if unknown:
            raise ValueError(f"{name} for relays not in the meet: {', '.join(sorted(unknown))}")

    runners: list[str] = []
    for c in costs.values():
        runners.extend(r for r in c.runners if r not in runners)

    pairs = []
    for a, b in overlaps or ():
        if a not in costs or b not in costs:
            raise ValueError(f"Overlap {a} / {b} names a relay that isn't in the meet")
        if a == b:
            raise ValueError(f"A relay can't overlap itself ({a})")
        pair = tuple(sorted((a, b), key=relays.index))
        if pair not in pairs:
            pairs.append(pair)

    limits: dict[str, int] = {}
    for r in runners:
        limit = (max_relays or {}).get(r, default_max_relays)
        if limit is None:
            continue
        if limit < 0 or int(limit) != limit:
            raise ValueError(f"Relay limit for {r} must be a whole number of at least 0")
        limits[r] = int(limit)
    unknown = set(max_relays or {}) - set(runners)
    if unknown:
        raise ValueError(f"Relay limits for runners not in the pool: {', '.join(sorted(unknown))}")

    matrices = {
        key: constrained_matrix(costs[key], locks.get(key), exclusions.get(key)) for key in relays
    }
    for key in relays:
        for leg, runner in (locks.get(key) or {}).items():
            if limits.get(runner, 1) == 0:
                raise InfeasibleError(f"{runner} is locked into the {costs[key].relay.name} but has no relays left")
    return _Problem(relays, costs, matrices, runners, pairs, limits)


def _independent(p: _Problem, locks, exclusions) -> dict[str, Lineup]:
    out = {}
    for key in p.relays:
        try:
            out[key] = hungarian(p.costs[key], (locks or {}).get(key), (exclusions or {}).get(key))
        except InfeasibleError as err:
            raise InfeasibleError(f"{p.costs[key].relay.name}: {err}") from None
    return out


def _lineup(cost: CostMatrix, c: np.ndarray, rows: list[int]) -> Lineup:
    return Lineup(
        tuple(cost.runners[i] for i in rows),
        tuple(float(c[i, j]) for j, i in enumerate(rows)),
    )


# ---------------------------------------------------------------- integer program


def optimize_meet(
    costs: dict[str, CostMatrix],
    overlaps=(),
    max_relays: dict[str, int] | None = None,
    default_max_relays: int | None = None,
    locks: dict[str, dict[int, str]] | None = None,
    exclusions: dict[str, set[str]] | None = None,
    k: int = 6,
) -> MeetResult:
    """Fastest meet plan plus the next ``k - 1`` alternatives.

    ``costs`` maps relay key to its cost matrix, in meet order. ``overlaps`` lists pairs of
    relay keys no runner may be in together. ``max_relays`` gives a per-runner limit on the
    number of relays; ``default_max_relays`` applies to everyone else (``None`` = no limit).
    ``locks`` and ``exclusions`` are per relay, as in :func:`solver.optimize`.
    """
    p = _prepare(costs, overlaps, max_relays, default_max_relays, locks, exclusions)
    independent = _independent(p, locks, exclusions)

    # One variable per (relay, runner, leg) with a finite cost.
    var_relay, var_runner, var_leg, var_cost = [], [], [], []
    runner_idx = {r: n for n, r in enumerate(p.runners)}
    for ri, key in enumerate(p.relays):
        c = p.matrices[key]
        for i, j in zip(*np.nonzero(np.isfinite(c))):
            var_relay.append(ri)
            var_runner.append(runner_idx[p.costs[key].runners[i]])
            var_leg.append(int(j))
            var_cost.append(float(c[i, j]))
    var_relay = np.array(var_relay, dtype=int)
    var_runner = np.array(var_runner, dtype=int)
    var_leg = np.array(var_leg, dtype=int)
    cost = np.array(var_cost)
    n_vars = len(cost)

    rows, cols, lo, hi = [], [], [], []

    def add(members, lower, upper):
        members = np.flatnonzero(members)
        rows.extend([len(lo)] * len(members))
        cols.extend(members.tolist())
        lo.append(lower)
        hi.append(upper)

    for ri, key in enumerate(p.relays):
        in_relay = var_relay == ri
        for j in range(p.costs[key].relay.n_legs):
            add(in_relay & (var_leg == j), 1, 1)  # every leg filled
        for n in np.unique(var_runner[in_relay]):
            add(in_relay & (var_runner == n), 0, 1)  # one leg per relay
    for a, b in p.overlaps:
        both = np.isin(var_relay, [p.relays.index(a), p.relays.index(b)])
        for n in np.unique(var_runner[both]):
            add(both & (var_runner == n), 0, 1)  # not in two overlapping relays
    for runner, limit in p.limits.items():
        mine = var_runner == runner_idx[runner]
        if mine.sum() > limit:
            add(mine, 0, limit)  # event limit

    base_rows, base_cols, base_lo, base_hi = list(rows), list(cols), list(lo), list(hi)
    plans: list[MeetPlan] = []
    chosen_sets: list[np.ndarray] = []
    for _ in range(max(k, 1)):
        rows, cols, lo, hi = list(base_rows), list(base_cols), list(base_lo), list(base_hi)
        for chosen in chosen_sets:  # forbid every plan already found
            mask = np.zeros(n_vars, dtype=bool)
            mask[chosen] = True
            add(mask, 0, len(chosen) - 1)
        A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(lo), n_vars)).tocsr()
        res = milp(
            cost,
            constraints=LinearConstraint(A, lo, hi),
            integrality=np.ones(n_vars),
            bounds=Bounds(0, 1),
            options={"mip_rel_gap": 0},
        )
        if res.status != 0 or res.x is None:
            if not plans:
                if res.status == 2:
                    raise InfeasibleError(
                        "No meet plan fits: the overlaps and event limits leave too few runners "
                        "to fill every relay"
                    )
                raise RuntimeError(f"Meet solver failed: {res.message}")
            break
        chosen = np.flatnonzero(res.x > 0.5)
        chosen_sets.append(chosen)
        plans.append(_plan_from(p, chosen, var_relay, var_runner, var_leg))

    plans.sort(key=lambda plan: round(plan.total, 6))
    return MeetResult(plans[0], plans[1:k], independent)


def _plan_from(p: _Problem, chosen, var_relay, var_runner, var_leg) -> MeetPlan:
    lineups = {}
    for ri, key in enumerate(p.relays):
        cost = p.costs[key]
        idx = {r: i for i, r in enumerate(cost.runners)}
        by_leg = [-1] * cost.relay.n_legs
        for v in chosen:
            if var_relay[v] == ri:
                by_leg[var_leg[v]] = idx[p.runners[var_runner[v]]]
        lineups[key] = _lineup(cost, p.matrices[key], by_leg)
    return MeetPlan(lineups)


# ---------------------------------------------------------------- checks


def check_plan(
    plan: MeetPlan, overlaps=(), max_relays=None, default_max_relays=None
) -> list[str]:
    """Problems with a meet plan (empty if it follows every rule)."""
    problems = []
    for key, lineup in plan.lineups.items():
        if len(set(lineup.runners)) != len(lineup.runners):
            problems.append(f"{key}: a runner is on two legs")
        if not all(math.isfinite(t) for t in lineup.leg_times):
            problems.append(f"{key}: a runner has no time for their leg")
    for a, b in overlaps or ():
        both = set(plan.lineups[a].runners) & set(plan.lineups[b].runners)
        for r in sorted(both):
            problems.append(f"{r} is in {a} and {b}, which overlap")
    runners = {r for l in plan.lineups.values() for r in l.runners}
    for r in sorted(runners):
        limit = (max_relays or {}).get(r, default_max_relays)
        n = len(plan.relays_of(r))
        if limit is not None and n > limit:
            problems.append(f"{r} is in {n} relays (limit {limit})")
    return problems


def brute_force_meet(
    costs: dict[str, CostMatrix],
    overlaps=(),
    max_relays: dict[str, int] | None = None,
    default_max_relays: int | None = None,
    locks: dict[str, dict[int, str]] | None = None,
    exclusions: dict[str, set[str]] | None = None,
    k: int = 6,
) -> list[MeetPlan]:
    """The ``k`` fastest meet plans by searching every combination of per-relay lineups.

    Branch and bound over each relay's full ranking (from :func:`solver.brute_force`), so it's
    fine for checking small meets but slow for big ones.
    """
    p = _prepare(costs, overlaps, max_relays, default_max_relays, locks, exclusions)
    rankings = [
        brute_force(costs[key], (locks or {}).get(key), (exclusions or {}).get(key)) for key in p.relays
    ]
    if any(not r for r in rankings):
        raise InfeasibleError("A relay can't be filled on its own")
    # Lower bound on the time the remaining relays add.
    rest = [sum(r[0].total for r in rankings[n:]) for n in range(len(rankings) + 1)]
    overlap_with = {key: set() for key in p.relays}
    for a, b in p.overlaps:
        overlap_with[a].add(b)
        overlap_with[b].add(a)

    heap: list[tuple[float, int, tuple]] = []  # max-heap of the k best by (-total)
    counter = itertools.count()

    def threshold() -> float:
        return -heap[0][0] if len(heap) >= k else math.inf

    def search(n: int, total: float, picked: list[Lineup], used: dict[str, list[str]]):
        if n == len(rankings):
            item = (-total, -next(counter), tuple(picked))
            if len(heap) < k:
                heapq.heappush(heap, item)
            else:
                heapq.heappushpop(heap, item)
            return
        key = p.relays[n]
        for lineup in rankings[n]:
            if total + lineup.total + rest[n + 1] > threshold() + TOL:
                break
            ok = True
            for r in lineup.runners:
                mine = used.get(r, [])
                if p.limits.get(r) is not None and len(mine) >= p.limits[r]:
                    ok = False
                elif overlap_with[key] & set(mine):
                    ok = False
                if not ok:
                    break
            if not ok:
                continue
            for r in lineup.runners:
                used.setdefault(r, []).append(key)
            search(n + 1, total + lineup.total, picked + [lineup], used)
            for r in lineup.runners:
                used[r].pop()

    search(0, 0.0, [], {})
    if not heap:
        raise InfeasibleError("No meet plan fits")
    found = sorted(heap, key=lambda t: (-t[0], -t[1]))
    return [MeetPlan(dict(zip(p.relays, lineups))) for _, _, lineups in found]
