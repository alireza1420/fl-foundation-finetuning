"""Pure pre-dispatch client scheduler for the CystoDS horizontal-FL planning study."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from random import Random
from typing import Iterable, Literal, Sequence

PRIMARY_CAP = 184_647_680
# Full-LoRA adapter tensor payload per client in EACH direction.
BYTES_PER_DIRECTION = {8: 1_154_048, 16: 2_308_096}
CLIENTS = (0, 1, 2, 3)
Policy = Literal["all", "random", "balanced"]
Budget = Literal["adapter", "inclusive"]


@dataclass(frozen=True)
class Round:
    index: int
    eligible: tuple[int, ...]
    selected: tuple[int, ...]
    up_bytes: int
    down_bytes: int
    control_bytes: int


@dataclass(frozen=True)
class Coverage:
    client: int
    eligible_rounds: int
    selected_rounds: int
    max_eligible_wait: int

    @property
    def selection_rate(self) -> float | None:
        return self.selected_rounds / self.eligible_rounds if self.eligible_rounds else None


@dataclass(frozen=True)
class Plan:
    rank: int
    policy: Policy
    seed: int
    byte_cap: int
    budget: Budget
    startup_control_bytes: int
    rounds: tuple[Round, ...]
    stop_reason: str

    @property
    def adapter_bytes(self) -> int:
        return sum(r.up_bytes + r.down_bytes for r in self.rounds)

    @property
    def inclusive_bytes(self) -> int:
        return self.adapter_bytes + self.startup_control_bytes + sum(r.control_bytes for r in self.rounds)

    @property
    def participations(self) -> int:
        return sum(len(r.selected) for r in self.rounds)

    @property
    def coverage(self) -> tuple[Coverage, ...]:
        result = []
        for c in CLIENTS:
            eligible = selected = wait = longest = 0
            for r in self.rounds:
                if c not in r.eligible:
                    continue
                eligible += 1
                if c in r.selected:
                    selected += 1
                    wait = 0
                else:
                    wait += 1
                    longest = max(longest, wait)
            result.append(Coverage(c, eligible, selected, longest))
        return tuple(result)


def _eligible(value: Iterable[int]) -> tuple[int, ...]:
    clients = tuple(value)
    if any(type(c) is not int or c not in CLIENTS for c in clients):
        raise ValueError(f"unknown client ID in {clients}; expected IDs {CLIENTS}")
    if len(set(clients)) != len(clients):
        raise ValueError(f"duplicate eligible client in {clients}")
    return tuple(sorted(clients))


class Selector:
    """One local RNG; call select before any client dispatch, in chronological order."""

    def __init__(self, policy: Policy, k: int, seed: int):
        if policy not in ("all", "random", "balanced"):
            raise ValueError(f"unknown policy {policy}")
        if type(k) is not int or not 1 <= k <= len(CLIENTS):
            raise ValueError("k must be 1..4")
        self.policy = policy
        self.k = k
        self._rng = Random(seed)
        self._block: list[int] = []
        self._can_block = len(CLIENTS) % k == 0
        self._deficit = {c: Fraction(0) for c in CLIENTS}

    def select(self, eligible: Iterable[int]) -> tuple[int, ...]:
        clients = _eligible(eligible)
        if self.policy == "all":
            if not clients:
                raise ValueError("all-client policy requires an eligible client")
            return clients
        if len(clients) < self.k:
            raise ValueError(f"need at least {self.k} eligible clients before dispatch")
        if self.policy == "random":
            return tuple(sorted(self._rng.sample(clients, self.k)))

        # Availability is an exogenous opportunity: exact rational debt avoids
        # drift from floating-point tie comparisons. Maintain it even in blocks
        # so a later unavailable round transitions without forgiving earlier debt.
        if len(clients) < len(CLIENTS):
            self._can_block = False
        for c in clients:
            self._deficit[c] += Fraction(self.k, len(clients))
        if self._can_block:
            if not self._block:
                self._block = list(CLIENTS)
                self._rng.shuffle(self._block)
            selected, self._block = self._block[:self.k], self._block[self.k:]
        else:
            priority = list(clients)
            self._rng.shuffle(priority)
            selected = sorted(priority, key=self._deficit.__getitem__, reverse=True)[:self.k]
        for c in selected:
            self._deficit[c] -= 1
        return tuple(sorted(selected))


def synthetic_availability(
    rounds: int, seed: int, *, k_min: int = 2,
    probabilities: Sequence[float] = (1.0, 0.9, 0.7, 0.55),
) -> tuple[tuple[int, ...], ...]:
    """Synthetic independent Bernoulli opportunities; resupply to k_min if needed."""
    if not 1 <= k_min <= len(CLIENTS) or rounds < 0:
        raise ValueError("invalid round count or k_min")
    if len(probabilities) != len(CLIENTS) or any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("provide four probabilities in [0,1]")
    rng = Random(seed)
    trace = []
    for _ in range(rounds):
        active = [c for c, p in zip(CLIENTS, probabilities) if rng.random() < p]
        if len(active) < k_min:
            active.extend(rng.sample([c for c in CLIENTS if c not in active], k_min - len(active)))
        trace.append(tuple(sorted(active)))
    return tuple(trace)


def plan(
    rank: int, policy: Policy, seed: int, *, k: int = 2,
    byte_cap: int = PRIMARY_CAP, budget: Budget = "adapter",
    startup_control_bytes: int = 0, per_round_control_bytes: int = 0,
    per_client_control_bytes: int = 0, max_rounds: int | None = None,
    availability: Sequence[Iterable[int]] | None = None,
) -> Plan:
    if rank not in BYTES_PER_DIRECTION:
        raise ValueError("only audited ranks 8 and 16 are supported")
    if budget not in ("adapter", "inclusive"):
        raise ValueError("budget must be adapter or inclusive")
    quantities = (byte_cap, startup_control_bytes, per_round_control_bytes, per_client_control_bytes)
    if any(type(q) is not int or q < 0 for q in quantities):
        raise ValueError("budget and control byte counts must be nonnegative integers")
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 0):
        raise ValueError("max_rounds must be a nonnegative integer")
    if budget == "inclusive" and startup_control_bytes > byte_cap:
        raise ValueError("startup controls alone exceed the inclusive cap")
    selector = Selector(policy, k, seed)
    trace = None if availability is None else tuple(_eligible(r) for r in availability)
    if trace is not None and any(len(r) < (1 if policy == "all" else k) for r in trace):
        raise ValueError("availability trace has too few eligible clients; no plan created")
    accepted: list[Round] = []
    used = startup_control_bytes if budget == "inclusive" else 0
    side = BYTES_PER_DIRECTION[rank]
    index = 0
    while True:
        if max_rounds is not None and index >= max_rounds:
            stop = "max_rounds"
            break
        if trace is not None and index >= len(trace):
            stop = "availability_exhausted"
            break
        eligible = CLIENTS if trace is None else trace[index]
        count = len(eligible) if policy == "all" else k
        control = per_round_control_bytes + per_client_control_bytes * count
        directional = count * side
        cost = 2 * directional + (control if budget == "inclusive" else 0)
        if used + cost > byte_cap:
            stop = "byte_cap"
            break
        selected = selector.select(eligible)
        accepted.append(Round(index + 1, eligible, selected, directional, directional, control))
        index += 1
        used += cost
    return Plan(rank, policy, seed, byte_cap, budget, startup_control_bytes, tuple(accepted), stop)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=BYTES_PER_DIRECTION, required=True)
    parser.add_argument("--policy", choices=("all", "random", "balanced"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--byte-cap", type=int, default=PRIMARY_CAP)
    parser.add_argument("--budget", choices=("adapter", "inclusive"), default="adapter")
    parser.add_argument("--startup-control-bytes", type=int, default=0)
    parser.add_argument("--per-round-control-bytes", type=int, default=0)
    parser.add_argument("--per-client-control-bytes", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, help="optional equal-round ceiling")
    parser.add_argument("--availability-seed", type=int, help="simulate opportunities with a separate RNG")
    args = vars(parser.parse_args())
    availability_seed = args.pop("availability_seed")
    trace = None
    if availability_seed is not None:
        trace = synthetic_availability(args["byte_cap"] // (2 * BYTES_PER_DIRECTION[args["rank"]]) + 1,
                                       availability_seed, k_min=args["k"])
    result = plan(**args, availability=trace)
    print(json.dumps({**asdict(result), "availability_seed": availability_seed,
                      "round_count": len(result.rounds), "participations": result.participations,
                      "adapter_bytes": result.adapter_bytes, "inclusive_bytes": result.inclusive_bytes,
                      "coverage": [{**asdict(c), "selection_rate": c.selection_rate}
                                   for c in result.coverage]}, indent=2))


if __name__ == "__main__":
    _main()
