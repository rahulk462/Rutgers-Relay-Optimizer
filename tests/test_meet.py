from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meet import brute_force_meet, check_plan, optimize_meet
from model import get_relay
from solver import InfeasibleError, optimize
from times import CostMatrix, build_cost_matrix, load_roster

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data.csv"


def make_cost(values, relay, names):
    r = get_relay(relay)
    times = pd.DataFrame(np.asarray(values, dtype=float), index=names, columns=[leg.name for leg in r.legs])
    return CostMatrix(r, times, pd.DataFrame("split", index=names, columns=times.columns))


def random_meet(seed, n_runners=6, relays=("4x100", "4x200", "4x400")):
    rng = np.random.default_rng(seed)
    names = [f"R{i}" for i in range(n_runners)]
    return {
        key: make_cost(rng.uniform(9.5, 11.5, size=(n_runners, 4)).round(2), key, names) for key in relays
    }


def totals(plans):
    return [round(p.total, 6) for p in plans]


@pytest.mark.parametrize("seed", range(15))
def test_no_constraints_matches_each_relay_alone(seed):
    costs = random_meet(seed)
    result = optimize_meet(costs)
    for key, cost in costs.items():
        assert result.best.lineups[key].total == pytest.approx(optimize(cost).best.total)
    assert result.constraint_cost == pytest.approx(0)


def scenario(seed):
    """A small meet the brute-force checker can search quickly, with binding constraints."""
    kind = seed % 3
    if kind == 0:  # two overlapping relays
        return random_meet(seed, 9, ("4x100", "4x200")), dict(overlaps=[("4x100", "4x200")], max_relays={"R0": 0})
    if kind == 1:  # three relays, event limits only
        return random_meet(seed, 7), dict(default_max_relays=2, max_relays={"R1": 1, "R3": 1})
    return random_meet(seed, 8), dict(overlaps=[("4x200", "4x400")], default_max_relays=2)


@pytest.mark.parametrize("seed", range(18))
def test_matches_brute_force_with_overlaps_and_limits(seed):
    costs, kwargs = scenario(seed)
    bf = brute_force_meet(costs, k=4, **kwargs)
    result = optimize_meet(costs, k=4, **kwargs)
    assert totals(result.ranked()) == pytest.approx(totals(bf))
    for plan in result.ranked():
        assert check_plan(plan, kwargs.get("overlaps"), kwargs.get("max_relays"), kwargs.get("default_max_relays")) == []
    assert result.constraint_cost >= -1e-9


def test_overlap_keeps_runner_out_of_both():
    # A is the best on every leg of both relays, but the relays overlap.
    names = list("ABCDEFGH")
    vals = np.full((8, 4), 11.0)
    vals[0] = 10.0
    costs = {"4x100": make_cost(vals, "4x100", names), "4x200": make_cost(vals * 2, "4x200", names)}
    free = optimize_meet(costs)
    assert "A" in free.best.lineups["4x100"].runners and "A" in free.best.lineups["4x200"].runners
    joint = optimize_meet(costs, overlaps=[("4x100", "4x200")])
    assert len(joint.best.relays_of("A")) == 1
    # A saves 2 s in the 4x200 and only 1 s in the 4x100, so A runs the 4x200.
    assert joint.best.relays_of("A") == ["4x200"]
    assert joint.constraint_cost == pytest.approx(1.0)


def test_event_limit():
    names = list("ABCDEFGH")
    vals = np.full((8, 4), 11.0)
    vals[0] = vals[1] = 10.0
    relays = ("4x100", "4x200", "4x400")
    costs = {k: make_cost(vals, k, names) for k in relays}
    result = optimize_meet(costs, max_relays={"A": 1}, default_max_relays=2)
    assert len(result.best.relays_of("A")) == 1
    assert len(result.best.relays_of("B")) == 2
    for r in names:
        assert len(result.best.relays_of(r)) <= 2


def test_locks_and_exclusions_per_relay():
    costs = random_meet(3, n_runners=9, relays=("4x100", "4x400"))
    locks = {"4x400": {3: "R5"}}
    exclusions = {"4x100": {"R5", "R6"}}
    result = optimize_meet(costs, locks=locks, exclusions=exclusions, overlaps=[("4x100", "4x400")], k=3)
    for plan in result.ranked():
        assert plan.lineups["4x400"].runners[3] == "R5"
        assert not {"R5", "R6"} & set(plan.lineups["4x100"].runners)
    bf = brute_force_meet(costs, locks=locks, exclusions=exclusions, overlaps=[("4x100", "4x400")], k=3)
    assert totals(result.ranked()) == pytest.approx(totals(bf))


def test_alternatives_are_distinct_and_sorted():
    costs = random_meet(9, n_runners=8)
    result = optimize_meet(costs, overlaps=[("4x100", "4x400")], default_max_relays=2, k=8)
    plans = result.ranked()
    assert len(plans) == 8
    assert len({p.key() for p in plans}) == 8
    assert totals(plans) == sorted(totals(plans))


def test_infeasible_meets():
    costs = random_meet(1, n_runners=6)
    # 12 legs to fill, 6 runners, at most one relay each.
    with pytest.raises(InfeasibleError):
        optimize_meet(costs, default_max_relays=1)
    # Every pair overlaps: 12 different runners needed.
    pairs = [("4x100", "4x200"), ("4x100", "4x400"), ("4x200", "4x400")]
    with pytest.raises(InfeasibleError):
        optimize_meet(costs, overlaps=pairs)
    with pytest.raises(InfeasibleError):
        optimize_meet(costs, locks={"4x100": {0: "R0"}}, max_relays={"R0": 0})
    with pytest.raises(InfeasibleError):
        optimize_meet(costs, exclusions={"4x100": {"R0", "R1", "R2"}})


def test_bad_inputs():
    costs = random_meet(2)
    with pytest.raises(ValueError):
        optimize_meet({})
    with pytest.raises(ValueError):
        optimize_meet(costs, overlaps=[("4x100", "DMR")])
    with pytest.raises(ValueError):
        optimize_meet(costs, overlaps=[("4x100", "4x100")])
    with pytest.raises(ValueError):
        optimize_meet(costs, max_relays={"Nobody": 1})
    with pytest.raises(ValueError):
        optimize_meet(costs, default_max_relays=-1)
    with pytest.raises(ValueError):
        optimize_meet(costs, locks={"DMR": {0: "R0"}})


def test_check_plan_flags_problems():
    costs = random_meet(4)
    plan = optimize_meet(costs).best
    overlaps = [("4x100", "4x200")]
    shared = set(plan.lineups["4x100"].runners) & set(plan.lineups["4x200"].runners)
    problems = check_plan(plan, overlaps, default_max_relays=1)
    assert len(problems) >= len(shared)


def test_sample_meet():
    roster = load_roster(SAMPLE)
    keys = ["4x100", "4x400", "DMR"]
    costs = {k: build_cost_matrix(roster, get_relay(k)) for k in keys}
    overlaps = [("4x100", "4x400")]
    result = optimize_meet(costs, overlaps=overlaps, default_max_relays=2, k=3)
    assert check_plan(result.best, overlaps, default_max_relays=2) == []
    assert result.best.total >= result.independent_total - 1e-9
    bf = brute_force_meet(costs, overlaps=overlaps, default_max_relays=2, k=1)
    assert result.best.total == pytest.approx(bf[0].total)
