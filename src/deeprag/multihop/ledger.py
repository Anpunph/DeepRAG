"""Fixed cohort journal. Never issues a live CallLedger claim."""
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterator

from deeprag.config import B03_ROOT, SETTINGS
from deeprag.data.contracts import DataError, canonical, digest, outside_repo
from deeprag.experiments.ledger import exclusive
from deeprag.generation.budget import BLOCKING, Usage, charge

from .profile import (
    ADAPTIVE, ARMS, E5_V2, E7, FEEDBACK_TASKS, PATHS, SERVICES, Profile, Trial, configuration, profile,
)

# Run identity lives here, independently of any export destination.
REGISTRY = B03_ROOT / "runs" / "p303-mock-v1"


@dataclass(frozen=True)
class Cap:
    requests: int
    tokens: int
    pairs: int
    nominal: int  # units of 1e-10 CNY

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 0 for n in asdict(self).values()):
            raise DataError("INVALID_BUDGET")

    def times(self, n: int) -> "Cap":
        return Cap(*(v * n for v in asdict(self).values()))


def quota(arm: str, service: str) -> Cap:
    if arm in E7:
        # Plan, bridge, gap query, two assessments, two answers and two verifications.
        # Account for one safe retry per operation, including the third retrieval.
        chat = Usage(7 * 4096 + 2 * SETTINGS.llm.max_input_tokens, 0, 9 * 522, None)
        llm = Cap(9, chat.total, 0, charge(SETTINGS.llm, chat))
        pairs = sum(E7[arm])
        return {"llm": llm, "embedding": Cap(3, 3 * 149, 0, 0),
                "reranker": Cap(3, 512 * pairs, pairs, 0),
                "all": Cap(15, llm.tokens + 3 * 149 + 512 * pairs, pairs, llm.nominal)}[service].times(2)
    # Equal-budget arms receive identical limits. Stage gates still forbid borrowing.
    pairs = 200 if arm in ("e5_natural", "e5_raw", "e6_natural", "e5_v2_natural", "e6_v2_natural") else 100
    return {"llm": Cap(6, 23612, 0, 248404000),
            "embedding": Cap(4, 596, 0, 0),
            "reranker": Cap(4, 512 * pairs, pairs, 0),
            "all": Cap(14, 24208 + 512 * pairs, pairs, 248404000)}[service]


@dataclass(frozen=True)
class Budget:
    total: Cap
    services: dict[str, Cap]
    arms: dict[str, Cap]
    seconds: int

    @classmethod
    def synthetic(cls, count: int, seconds: int = 300, *, feedback: bool = False) -> "Budget":
        largest = "e7_natural" if feedback else "e5_natural"
        arms = (*ARMS, *ADAPTIVE, *E5_V2, *(E7 if feedback else ()))
        caps = {a: quota(a, "all").times(count) for a in arms}
        if feedback:
            caps["e6_v2_equal"] = caps["e7_equal"]
        return cls(quota(largest, "all").times(count),
                   {s: quota(largest, s).times(count) for s in PATHS}, caps, seconds)

    def validate(self) -> None:
        if (type(self.seconds) is not int or self.seconds <= 0
                or self.services.keys() != PATHS.keys()
                or not set(ARMS) <= self.arms.keys() <= set((*ARMS, *ADAPTIVE, *E5_V2, *E7))
                or any(type(c) is not Cap for c in
                       [self.total, *self.services.values(), *self.arms.values()])):
            raise DataError("INVALID_BUDGET")


def _check_limits(budget: Budget, calls: list[dict], new: dict, quota_arm: str) -> None:
    rows = [*calls, new]
    arm, service, key = new["arm"], new["service"], new["trial"]
    local = [r for r in rows if r["trial"] == key]
    arm_group = "e5_natural" if arm == "e5_raw" else arm
    shared = {"e5_natural", "e5_raw"} if arm_group == "e5_natural" else {arm}
    groups = [
        (budget.total, rows),
        (budget.services[service], [r for r in rows if r["service"] == service]),
        (budget.arms[arm_group], [r for r in rows if r["arm"] in shared]),
        (quota(quota_arm, "all"), local),
        (quota(quota_arm, service), [r for r in local if r["service"] == service]),
    ]
    for cap, group in groups:
        for name, limit in asdict(cap).items():
            if sum(r["cost"][name] for r in group) > limit:
                raise DataError("BUDGET_" + name.upper())


def check_history(op: str, history: list[dict], authority: str) -> None:
    if not 1 <= len(history) <= 2:
        raise DataError("ORPHAN_RESERVATION")
    for n, row in enumerate(history, 1):
        identity = digest([op, row["request"], row["parent"], row["reserved"],
                           row["cache"], authority])
        if (row["op"] != op or type(row["attempt"]) is not int or row["attempt"] != n
                or row["binding"] != identity
                or row["binding"] != history[0]["binding"]
                or n == 2 and history[0]["state"] != "retry"):
            raise DataError("CALL_CONFLICT")
        if row["state"] in ("received", "settled", "retry", "failed"):
            receipt = row.get("receipt")
            if (not isinstance(receipt, dict) or receipt.get("binding") != identity
                    or type(receipt.get("attempt")) is not int or receipt.get("attempt") != n
                    or digest(receipt) != row["receipt_digest"]
                    or receipt["outcome"] == "settled" and not isinstance(receipt.get("output"), dict)
                    or row["state"] != "received" and (
                        receipt["outcome"] != row["state"] or digest(receipt["cost"]) != digest(row["cost"]))):
                raise DataError("INVALID_RECEIPT")
        elif row["state"] not in ("reserved", "sent", "unknown", "cached"):
            raise DataError("INVALID_STATE")


def _pin_attempts(state: dict, op: str) -> None:
    """Update the trial's recovery checkpoint atomically with each attempt transition."""
    history = state["calls"][op]
    start = state["nodes"].get(history[0]["trial"] + "/start")
    if start is not None:  # Low-level budget probes do not open a trial.
        start["operations"][op] = digest(history)


def _operations(state: dict, key: str, authority: str) -> dict:
    start = state["nodes"].get(key + "/start")
    if not start:
        raise DataError("MISSING_START")
    if (start["parent"] != authority or start["started"] != start["completed"]
            or start["output"] != {"started": start["started"]}
            or digest(start["output"]) != start["digest"]):
        raise DataError("CHECKPOINT_CONFLICT")
    actual = {op: digest(history) for op, history in state["calls"].items()
              if history[0]["trial"] == key}
    if actual != start.get("operations"):
        raise DataError("ATTEMPT_CHECKPOINT_DRIFT")
    return actual


def _check_state(state: dict, authority: str) -> None:
    for op, history in state["calls"].items():
        check_history(op, history, authority)
        for row in history:
            if row["state"] == "cached":
                source = state["calls"][row["from"]][-1]
                if (source["state"] != "settled" or source["cache"] != row["cache"]
                        or source["request"] != row["request"]):
                    raise DataError("CACHE_IDENTITY")


@dataclass(frozen=True)
class Batch:
    run_id: str
    binding: str
    budget: Budget
    deadline: float
    members: tuple[tuple[str, str], ...]
    experiment: Profile | None = None

    @property
    def root(self) -> Path:
        return REGISTRY / self.run_id

    @classmethod
    def approve(cls, run_id: str, entries: list, budget: Budget, *,
                experiment: Profile | None = None, cohort: str = "") -> "Batch":
        """The trusted builder binds all visible projections before dispatch."""
        p = experiment or profile()
        members, scopes, questions = {}, {}, {}
        for trial, index in entries:
            trial.validate(index, p)
            if trial.arm in (*ADAPTIVE, *E5_V2, *E7) and trial.arm not in budget.arms:
                raise DataError("INVALID_BUDGET")
            scope = trial.scope
            group = scope.split, scope.protocol, scope.owner
            subject = trial.item.sample_id
            version = (scope, trial.index, trial.backend, trial.meter)
            if (scopes.setdefault(group, version) != version or trial.key in members
                    or questions.setdefault(subject, (scope.split, trial.item.question))
                    != (scope.split, trial.item.question)):
                raise DataError("INCONSISTENT_MEMBERS")
            members[trial.key] = digest(asdict(trial))
        return cls._register(run_id, members, budget, experiment, cohort)

    @classmethod
    def _register(cls, run_id, members, budget, experiment, cohort):
        """Persist a validated cohort, including review-only jobs from a sealed run."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id) or not members:
            raise DataError("INVALID_RUN")
        budget.validate()
        folder = REGISTRY / run_id
        if folder.absolute() != outside_repo(folder):
            raise DataError("INVALID_RUN_PATH")
        folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        manifest = dict(run=run_id, root=str(folder), members=members, order=list(members),
                        config=configuration(), budget=asdict(budget))
        if experiment:
            manifest.update(experiment=asdict(experiment), cohort=cohort)
        path = folder / "batch.sqlite"
        allocation = folder.parent / (run_id + ".binding")
        with exclusive(folder.parent):
            if not folder.exists():
                if allocation.exists() or allocation.is_symlink():
                    raise DataError("MISSING_LEDGER")
                folder.mkdir(mode=0o700)
                for key in members:
                    (folder / digest(key)).mkdir(mode=0o700)
                deadline = time.time() + budget.seconds
                initial = dict(calls={}, nodes={}, seals={}, active={})
                binding = digest([manifest, deadline])
                db = sqlite3.connect(path)
                try:
                    with db:
                        db.execute("CREATE TABLE batch(manifest BLOB, deadline REAL, "
                                   "state BLOB, checksum TEXT)")
                        db.execute("INSERT INTO batch VALUES(?,?,?,?)",
                                   (canonical(manifest), deadline, canonical(initial),
                                    digest([binding, initial])))
                finally:
                    db.close()
                with allocation.open("x", encoding="ascii") as marker:
                    marker.write(binding)
            if path.is_symlink() or not path.is_file():
                raise DataError("MISSING_LEDGER")
            db = sqlite3.connect(path)
            try:
                rows = db.execute("SELECT manifest, deadline FROM batch").fetchall()
                if len(rows) != 1 or rows[0][0] != canonical(manifest):
                    raise DataError("BATCH_DRIFT")
                deadline = rows[0][1]
            finally:
                db.close()
        binding = digest([manifest, deadline])
        if (allocation.is_symlink() or not allocation.is_file()
                or allocation.read_bytes() != binding.encode()):
            raise DataError("BATCH_DRIFT")
        return cls(run_id, binding, budget, deadline, tuple(members.items()), experiment)

    @contextmanager
    def transaction(self, trial: Trial, *, check_config: bool = False) -> Iterator[dict]:
        path = self.root / "batch.sqlite"
        marker = REGISTRY / (self.run_id + ".binding")
        if (path.is_symlink() or not path.is_file() or outside_repo(path) != path
                or marker.is_symlink() or not marker.is_file()
                or marker.read_bytes() != self.binding.encode()):
            raise DataError("MISSING_LEDGER")
        db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                (manifest, deadline, raw, checksum), = db.execute("SELECT * FROM batch")
                registered = json.loads(manifest)
                if (digest([registered, deadline]) != self.binding or self.deadline != deadline
                        or registered.get("experiment") != (asdict(self.experiment) if self.experiment else None)
                        or registered["budget"] != asdict(self.budget)
                        or registered["root"] != str(self.root)
                        or registered["order"] != [k for k, _ in self.members]
                        or registered["members"] != dict(self.members)
                        or registered["members"].get(trial.key) != digest(asdict(trial))
                        or check_config and digest(registered["config"]) != digest(configuration())):
                    raise DataError("BATCH_DRIFT")
                state = json.loads(raw)
                if digest([self.binding, state]) != checksum or canonical(state) != raw:
                    raise DataError("LEDGER_INTEGRITY")
                _check_state(state, self.binding)
                yield state
                if canonical(state) != raw:
                    _check_state(state, self.binding)
                    db.execute("UPDATE batch SET state=?,checksum=?",
                               (canonical(state), digest([self.binding, state])))
        except (ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            raise DataError("INVALID_LEDGER") from exc
        finally:
            db.close()

    def order(self, trials: list[Trial]) -> tuple[str, ...]:
        """Return frozen order, even when independent workers finish out of order."""
        if (not trials or len(trials) != len(self.members)
                or {t.key: digest(asdict(t)) for t in trials} != dict(self.members)):
            raise DataError("INCOMPLETE_BATCH")
        return tuple(k for k, _ in self.members)


class Journal:
    def __init__(self, batch: Batch, trial: Trial) -> None:
        self.batch, self.trial = batch, trial
        self.key = trial.key
        self.profile = batch.experiment or profile()
        # The paired baseline shares the E7 ceiling but keeps its own two-step gates.
        self.quota_arm = trial.arm
        if trial.arm == "e6_v2_equal" and replace(trial, arm="e7_equal").key in dict(batch.members):
            self.quota_arm = "e7_equal"
        self.lock = batch.root / digest(self.key)
        self.deadline = batch.deadline

    def tx(self, **options):
        return self.batch.transaction(self.trial, **options)

    def remaining(self) -> float:
        return self.deadline - time.time()

    def recover(self) -> None:
        # Called only while holding the per-trial lock. No live owner can still dispatch.
        with self.tx(check_config=True) as state:
            key = self.key + "/start"
            if key not in state["nodes"]:
                if (any(k.startswith(self.key + "/") for k in (*state["nodes"], *state["active"]))
                        or any(h[0]["trial"] == self.key for h in state["calls"].values())):
                    raise DataError("MISSING_START")
                now = time.time()
                start = {"started": now}
                state["nodes"][key] = dict(started=now, completed=now, output=start, operations={},
                                           digest=digest(start), parent=self.batch.binding)
            _operations(state, self.key, self.batch.binding)
            self.deadline = min(self.batch.deadline,
                                state["nodes"][key]["started"] + self.profile.trial_seconds)
            for history in state["calls"].values():
                row = history[-1]
                if row["state"] != "sent":
                    continue
                if row["trial"] != self.key:
                    # An active peer still owns its in-flight request. A released
                    # lock with no durable response means unknown dispatch status.
                    try:
                        with exclusive(self.batch.root / digest(row["trial"])):
                            pass
                    except DataError as error:
                        if error.code == "RUN_BUSY":
                            continue
                        raise
                row.update(state="unknown", reason="DISPATCH_UNKNOWN")
                _pin_attempts(state, row["op"])
            frozen = any(h[-1]["state"] == "unknown" for h in state["calls"].values())
        if frozen:
            raise DataError("FROZEN")

    def begin(self, name: str, parent: str) -> None:
        key = self.key + "/" + name
        with self.tx() as state:
            old = state["nodes"].get(key) or state["active"].setdefault(
                key, dict(started=time.time(), parent=parent))
            if old["parent"] != parent:
                raise DataError("CHECKPOINT_CONFLICT")

    def node(self, name: str, parent: str, value=None):
        key = self.key + "/" + name
        with self.tx() as state:
            old = state["nodes"].get(key)
            if old is not None:
                if (old["parent"] != parent or digest(old["output"]) != old["digest"]
                        or value is not None and digest(value) != old["digest"]):
                    raise DataError("CHECKPOINT_CONFLICT")
                return old["output"]
            if value is not None:
                if self.key in state["seals"]:
                    raise DataError("SEALED")
                active = state["active"].pop(key, None)
                if active and active["parent"] != parent:
                    raise DataError("CHECKPOINT_CONFLICT")
                now = time.time()
                state["nodes"][key] = dict(parent=parent, output=value, digest=digest(value),
                                           started=active["started"] if active else now, completed=now)
                return value

    def operation(self, step: str, task: str) -> str:
        return "/".join((self.batch.run_id, self.key, step, SERVICES[task], task))

    def reserve(self, step: str, task: str, request: str, parent: str, limit: Cap,
                cache: str | None) -> dict:
        if task not in SERVICES or task in FEEDBACK_TASKS and self.trial.arm not in E7:
            raise DataError("UNAPPROVED_TASK")
        if task in ("embed", "rerank"):
            if step not in [f"retrieve_{i}" for i in range(1, self.trial.hops + 1)]:
                raise DataError("UNAPPROVED_STEP")
            depth = self.profile.depth(self.trial.arm, int(step[-1]))
            if ((task == "embed" and (limit.pairs or limit.tokens > 149))
                    or task == "rerank" and not 1 <= limit.pairs <= depth):
                raise DataError("STEP_BUDGET")
        elif step != task or task != "answer" and self.trial.hops < 2:
            raise DataError("UNAPPROVED_STEP")
        if limit.requests != 1 or not limit.tokens:
            raise DataError("INVALID_RESERVATION")
        service, op = SERVICES[task], self.operation(step, task)
        binding = digest([op, request, parent, asdict(limit), cache, self.batch.binding])
        with self.tx() as state:
            calls = state["calls"]
            history = calls.get(op, [])
            if history:
                row = history[-1]
                if row["binding"] != binding:
                    raise DataError("REQUEST_REPLACED")
                if row["state"] == "cached":
                    return calls[row["from"]][-1]
                if row["state"] != "retry":
                    return row
            if self.key in state["seals"]:
                raise DataError("SEALED")
            if len(history) > self.profile.max_retries:
                raise DataError("RETRIES_EXHAUSTED")
            rows = [r for group in calls.values() for r in group]
            self.guard(rows)
            now = time.time()
            candidate = dict(op=op, trial=self.key, arm=self.trial.arm, service=service,
                             task=task, attempt=len(history) + 1, request=request, parent=parent,
                             cache=cache, binding=binding, state="reserved", started=now,
                             reserved=asdict(limit), cost=asdict(limit))
            for other in rows:
                if cache and other["cache"] == cache and other["op"] != op:
                    if other["request"] != request:
                        raise DataError("CACHE_IDENTITY")
                    if other["state"] == "settled" and not history:
                        candidate.update(state="cached", cost=asdict(Cap(0, 0, 0, 0)),
                                         **{"from": other["op"]})
                        calls[op] = [candidate]
                        _pin_attempts(state, op)
                        return other
                    if other["state"] in ("reserved", "sent", "received"):
                        raise DataError("CACHE_BUSY")
            _check_limits(self.batch.budget, rows, candidate, self.quota_arm)
            calls.setdefault(op, []).append(candidate)
            _pin_attempts(state, op)
            return candidate

    def guard(self, rows: list) -> None:
        if any(row["state"] == "unknown" for row in rows):
            raise DataError("FROZEN")
        if self.remaining() <= 0:
            raise DataError("DEADLINE")
        if any(r.get("receipt", {}).get("reason") in BLOCKING for r in rows):
            raise DataError("DISPATCH_STOPPED")

    def transition(self, row: dict, new: str, **fields) -> dict:
        with self.tx() as state:
            current = state["calls"][row["op"]][-1]
            if current != row or current["trial"] != self.key:
                raise DataError("ATTEMPT_CONFLICT")
            legal = {"reserved": ("sent",), "sent": ("unknown", "received"),
                     "received": ("settled", "retry", "failed")}
            if new not in legal.get(row["state"], ()):
                raise DataError("ATTEMPT_CONFLICT")
            if new == "sent":
                rows = [r for group in state["calls"].values() for r in group]
                self.guard(rows)
                peers = [r for r in rows if r["service"] == row["service"]]
                now = time.time()
                recent = [r for r in peers if r.get("sent", 0) > now - 60]
                limit = getattr(SETTINGS, row["service"])
                if sum(r["state"] == "sent" for r in peers) >= limit.concurrency:
                    return {"wait": .01}
                rpm, tpm = ((limit.rpm, limit.tpm) if row["service"] == "llm"
                            else (120, 200000))
                wait = max((r.get("cooldown", 0) - now for r in peers), default=0)
                if (len(recent) >= rpm or
                        sum(r["cost"]["tokens"] for r in recent) + row["cost"]["tokens"] > tpm):
                    wait = max(wait, min(r["sent"] for r in recent) + 60 - now)
                if wait > 0:
                    return {"wait": wait}
                fields["sent"] = now
            current.update(state=new, **fields)
            _pin_attempts(state, row["op"])
            return current

    def records(self) -> list:
        with self.tx() as state:
            return export_records(state, self.key)


def export_records(state: dict, key: str) -> list[dict]:
    rows = []
    for history in state["calls"].values():
        for row in history:
            if row["trial"] != key:
                continue
            if row["state"] == "cached":
                # Bind the donor's receipt without exporting its other requests or text.
                source = state["calls"][row["from"]][-1]
                origin = {k: source[k] for k in ("parent", "attempt", "settled", "reserved")}
                row = dict(row, receipt=source["receipt"], origin=origin,
                           receipt_digest=source["receipt_digest"])
            rows.append(row)
    return rows


def checkpoints(state: dict, key: str, authority: str) -> dict:
    """Export only completed parents and digests. The result itself wraps this list."""
    prefix = key + "/"
    if any(k.startswith(prefix) for k in state["active"]):
        raise DataError("INCOMPLETE_STEPS")
    stamps = {"operations": _operations(state, key, authority)}
    for path, node in state["nodes"].items():
        if not path.startswith(prefix):
            continue
        name = path[len(prefix):]
        if digest(node["output"]) != node["digest"] or node["started"] > node["completed"]:
            raise DataError("CHECKPOINT_CONFLICT")
        if name not in ("start", "result"):
            stamps[name] = [node["parent"], node["digest"]]
    return stamps
