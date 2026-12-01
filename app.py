"""Streamlit page for the relay lineup optimizer. Run with ``streamlit run app.py``."""

from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd
import streamlit as st

from meet import optimize_meet
from model import RELAYS, Relay, get_relay, open_column
from solver import InfeasibleError, evaluate, optimize, rank_of, sensitivity
from times import DEFAULT_ADJUSTMENTS, Adjustment, build_cost_matrix, clean_roster, format_time

SAMPLE = Path(__file__).with_name("sample_data.csv")
ANY = "(any)"
NONE = "(none)"
ONE_RELAY = "One relay"
WHOLE_MEET = "Whole meet"
EVENTS_COL = "individual_events"  # optional roster column: individual events a runner is entered in
DEFAULT_MEET = ["4x100", "4x400", "DMR"]

st.set_page_config(page_title="Relay Lineup Optimizer", page_icon="🏃", layout="wide")
st.title("Relay lineup optimizer")
st.caption(
    "Enter each runner's times and get the fastest lineup: who runs, and on which leg, "
    "plus how much time each alternative costs."
)


# ---------------------------------------------------------------- shared pieces


def times_editor(raw: pd.DataFrame, relays: list[Relay], key: str) -> pd.DataFrame:
    """Editable table of the times the chosen relays need; returns the cleaned roster."""
    opens, splits = [], []
    for relay in relays:
        for leg in relay.legs:
            if (c := open_column(leg.leg_type.open_event)) not in opens:
                opens.append(c)
            splits.append(relay.split_column(leg.number))
    cols = ["runner", *opens, *splits]
    for col in cols:
        if col not in raw.columns:
            raw[col] = ""

    st.subheader("1. Runner times")
    st.write(
        "Seconds (`10.85`) or minutes (`4:05.3`). A split for a specific leg (e.g. `4x100_leg3`) "
        "is used as is; otherwise the open time is converted with the leg adjustments below. "
        "Add rows for more runners."
    )
    edited = st.data_editor(raw[cols], num_rows="dynamic", width="stretch", hide_index=True, key=key)
    try:
        return clean_roster(edited)
    except ValueError as err:
        st.error(str(err))
        st.stop()


def adjustments_editor(relays: list[Relay], key: str) -> dict[str, Adjustment]:
    st.subheader("2. Leg adjustments")
    st.write("Expected leg time = open time × factor + offset (seconds). These are starting guesses; edit them.")
    leg_types = list(dict.fromkeys(leg.leg_type for relay in relays for leg in relay.legs))
    adj_df = pd.DataFrame(
        {
            "leg type": [lt.label for lt in leg_types],
            "from open": [lt.open_event if lt.open_event == "hurdles" else f"{lt.open_event} m" for lt in leg_types],
            "factor": [DEFAULT_ADJUSTMENTS[lt.key].factor for lt in leg_types],
            "offset (s)": [DEFAULT_ADJUSTMENTS[lt.key].offset for lt in leg_types],
        }
    )
    adj_edit = st.data_editor(
        adj_df,
        hide_index=True,
        disabled=["leg type", "from open"],
        column_config={
            "factor": st.column_config.NumberColumn(format="%.3f", step=0.001),
            "offset (s)": st.column_config.NumberColumn(format="%.2f", step=0.05),
        },
        key=key,
    )
    return {
        lt.key: Adjustment(float(row["factor"]), float(row["offset (s)"]))
        for lt, (_, row) in zip(leg_types, adj_edit.iterrows())
    }


def lineup_table(relay: Relay, lineup, cost) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "leg": [leg.name for leg in relay.legs],
            "runner": lineup.runners,
            "predicted": [format_time(t) for t in lineup.leg_times],
            "based on": [cost.sources.at[r, leg.name] for r, leg in zip(lineup.runners, relay.legs)],
        }
    )


def leg_header(leg) -> None:
    unit = "m hurdles" if leg.leg_type.open_event == "hurdles" else "m"
    st.markdown(f"**{leg.name}** · {leg.distance_m} {unit}")
    st.caption(leg.leg_type.description)


# ---------------------------------------------------------------- inputs
with st.sidebar:
    mode = st.radio("Optimize", [ONE_RELAY, WHOLE_MEET], horizontal=True)
    if mode == ONE_RELAY:
        relay_key = st.selectbox("Relay", list(RELAYS), format_func=lambda k: RELAYS[k].name)
    else:
        meet_keys = st.multiselect(
            "Relays at this meet",
            list(RELAYS),
            default=DEFAULT_MEET,
            format_func=lambda k: RELAYS[k].name,
        )
    upload = st.file_uploader("Roster CSV", type="csv", help="Leave empty to use the sample roster.")
    n_alternatives = st.slider("Alternatives to show", 1, 15, 5)

raw = pd.read_csv(upload if upload is not None else SAMPLE, dtype=str).fillna("")
if upload is None:
    st.info("Using the made-up sample roster. Upload your own CSV in the sidebar, or edit the table below.")
individual_events: dict[str, int] = {}
if EVENTS_COL in raw.columns:
    for name, n in zip(raw["runner"].astype(str).str.strip(), raw.pop(EVENTS_COL)):
        try:
            individual_events[name] = int(float(n)) if str(n).strip() else 0
        except ValueError:
            individual_events[name] = 0
source_name = getattr(upload, "name", "sample")


# ---------------------------------------------------------------- one relay
def single_relay_page(relay: Relay) -> None:
    roster = times_editor(raw, [relay], key=f"roster_{relay.key}_{source_name}")
    adjustments = adjustments_editor([relay], key=f"adj_{relay.key}")

    cost_all = build_cost_matrix(roster, relay, adjustments)
    pool = [r for r in cost_all.runners if (cost_all.sources.loc[r] != "missing").any()]

    st.subheader("3. Who's available")
    c1, c2 = st.columns(2)
    with c1:
        out = st.multiselect("Out", pool, help="Runners who can't run this relay.")
    available = [r for r in pool if r not in out]
    with c2:
        st.write(f"**{len(available)} available:** " + (", ".join(available) or "none"))

    leg_cols = st.columns(relay.n_legs)
    locks: dict[int, str] = {}
    preferred: list[str] = []
    for j, (leg, col) in enumerate(zip(relay.legs, leg_cols)):
        with col:
            leg_header(leg)
            lock = st.selectbox("Lock", [ANY, *available], key=f"lock_{relay.key}_{j}")
            if lock != ANY:
                locks[j] = lock
            pref = st.selectbox("Your lineup", [NONE, *available], key=f"pref_{relay.key}_{j}")
            preferred.append(pref)

    cost = build_cost_matrix(roster, relay, adjustments, runners=available)
    try:
        result = optimize(cost, k=n_alternatives + 1, locks=locks)
    except InfeasibleError as err:
        st.error(f"No lineup possible: {err}")
        st.stop()

    st.divider()
    best = result.best
    st.subheader(f"Fastest lineup: {format_time(best.total)}")
    st.dataframe(lineup_table(relay, best, cost), hide_index=True, width="stretch")

    if any(p != NONE for p in preferred):
        if NONE in preferred:
            st.warning("Pick a runner for every leg to compare your lineup.")
        elif len(set(preferred)) < len(preferred):
            st.warning("Your lineup uses the same runner twice.")
        else:
            mine = evaluate(cost, preferred)
            gap = mine.total - best.total
            if gap <= 1e-9:
                st.success(f"Your lineup ({format_time(mine.total)}) is the fastest.")
            else:
                place = rank_of(mine, result.all_lineups) if all(
                    mine.runners[j] == r for j, r in locks.items()
                ) else None
                where = f", #{place} of {result.n_feasible} possible lineups" if place else ""
                st.warning(f"Your lineup ({format_time(mine.total)}) is **{gap:.2f} s slower**{where}.")

    st.subheader("Next fastest alternatives")
    if result.alternatives:
        rows = []
        for n, alt in enumerate(result.alternatives, start=2):
            row = {"#": n}
            row.update({leg.name: r for leg, r in zip(relay.legs, alt.runners)})
            row["total"] = format_time(alt.total)
            row["slower by"] = f"+{alt.total - best.total:.2f} s"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.write("This is the only possible lineup.")

    st.subheader("What would change the order")
    sens = sensitivity(result, cost)
    if sens:
        lines = []
        for s in sens:
            leg_name = relay.legs[s.leg].name
            if s.in_lineup:
                lines.append(f"- **{s.runner}** ({leg_name}) can be up to **{s.seconds:.2f} s** slower before the best lineup changes.")
            else:
                lines.append(f"- **{s.runner}** would need to be **{s.seconds:.2f} s** faster on {leg_name} to make the lineup.")
        st.markdown("\n".join(lines))

    with st.expander("Expected time for every runner on every leg"):
        st.dataframe(cost.times.map(format_time), width="stretch")
        st.caption("— means no time for that leg. Splits are used as entered; everything else is converted.")


# ---------------------------------------------------------------- whole meet
def meet_page(keys: list[str]) -> None:
    if not keys:
        st.warning("Pick the relays being run at this meet in the sidebar.")
        st.stop()
    relays = [get_relay(k) for k in keys]
    tag = "_".join(keys)
    roster = times_editor(raw, relays, key=f"meet_roster_{tag}_{source_name}")
    adjustments = adjustments_editor(relays, key=f"meet_adj_{tag}")

    full = {r.key: build_cost_matrix(roster, r, adjustments) for r in relays}
    pool = [n for n in roster.index if any((c.sources.loc[n] != "missing").any() for c in full.values())]

    st.subheader("3. Meet rules")
    pairs = [f"{a} + {b}" for a, b in itertools.combinations(keys, 2)]
    picked = st.multiselect(
        "Relays that overlap",
        pairs,
        help="No runner is put in both relays of an overlapping pair (too close together on the schedule).",
        key=f"meet_overlaps_{tag}",
    )
    overlaps = [tuple(p.split(" + ")) for p in picked]
    c1, c2 = st.columns(2)
    with c1:
        event_limit = st.number_input(
            "Event limit per athlete",
            min_value=1,
            max_value=12,
            value=4,
            help="Events an athlete may enter at this meet, relays and individual events together.",
        )
        out = st.multiselect("Out for the meet", pool, key=f"meet_out_{tag}")
    available = [r for r in pool if r not in out]
    with c2:
        st.caption("Individual events each runner is already entered in. These count against the limit.")
        events_edit = st.data_editor(
            pd.DataFrame(
                {"runner": available, "individual events": [individual_events.get(r, 0) for r in available]}
            ),
            hide_index=True,
            disabled=["runner"],
            column_config={"individual events": st.column_config.NumberColumn(min_value=0, step=1, format="%d")},
            key=f"meet_events_{tag}_{source_name}",
        )
    entered = {
        row["runner"]: int(row["individual events"]) if pd.notna(row["individual events"]) else 0
        for _, row in events_edit.iterrows()
    }
    max_relays = {r: max(0, int(event_limit) - entered.get(r, 0)) for r in available}

    st.subheader("4. Locks and exclusions")
    locks: dict[str, dict[int, str]] = {}
    exclusions: dict[str, set[str]] = {}
    for relay in relays:
        with st.expander(relay.name):
            excl = st.multiselect("Out of this relay", available, key=f"meet_excl_{relay.key}")
            if excl:
                exclusions[relay.key] = set(excl)
            choices = [r for r in available if r not in excl]
            relay_locks = {}
            for j, (leg, col) in enumerate(zip(relay.legs, st.columns(relay.n_legs))):
                with col:
                    leg_header(leg)
                    lock = st.selectbox("Lock", [ANY, *choices], key=f"meet_lock_{relay.key}_{j}")
                    if lock != ANY:
                        relay_locks[j] = lock
            if relay_locks:
                locks[relay.key] = relay_locks

    costs = {r.key: build_cost_matrix(roster, r, adjustments, runners=available) for r in relays}
    try:
        result = optimize_meet(
            costs,
            overlaps=overlaps,
            max_relays=max_relays,
            locks=locks,
            exclusions=exclusions,
            k=n_alternatives + 1,
        )
    except InfeasibleError as err:
        st.error(f"No meet plan possible: {err}")
        st.stop()

    st.divider()
    best = result.best
    st.subheader(f"Fastest meet plan: {format_time(best.total)} across {len(relays)} relays")
    if result.constraint_cost > 1e-6:
        st.write(
            f"Picking each relay's fastest lineup on its own would total "
            f"{format_time(result.independent_total)}, but that breaks the meet rules. "
            f"Following them costs **{result.constraint_cost:.2f} s** in all."
        )
    else:
        st.write("Every relay gets its own fastest lineup; the meet rules don't cost any time.")

    per_row = min(len(relays), 3)
    for start in range(0, len(relays), per_row):
        for col, relay in zip(st.columns(per_row), relays[start : start + per_row]):
            with col:
                lineup = best.lineups[relay.key]
                st.markdown(f"**{relay.name}: {format_time(lineup.total)}**")
                st.dataframe(lineup_table(relay, lineup, costs[relay.key]), hide_index=True, width="stretch")
                gap = lineup.total - result.independent[relay.key].total
                if gap > 1e-6:
                    st.caption(f"{gap:.2f} s slower than this relay's best on its own, to free runners for other relays.")

    st.subheader("Who runs what")
    st.dataframe(
        pd.DataFrame(
            {
                "runner": available,
                "relays": [", ".join(best.relays_of(r)) or "—" for r in available],
                "relays run": [len(best.relays_of(r)) for r in available],
                "relays allowed": [max_relays[r] for r in available],
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Next fastest meet plans")
    if result.alternatives:
        rows = []
        for n, alt in enumerate(result.alternatives, start=2):
            changes = [
                f"{k}: {', '.join(alt.lineups[k].runners)}"
                for k in keys
                if alt.lineups[k].runners != best.lineups[k].runners
            ]
            rows.append(
                {
                    "#": n,
                    "total": format_time(alt.total),
                    "slower by": f"+{alt.total - best.total:.2f} s",
                    "what changes (legs 1 to 4)": "; ".join(changes),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.write("This is the only possible meet plan.")


if mode == ONE_RELAY:
    single_relay_page(get_relay(relay_key))
else:
    meet_page(meet_keys)
