"""Private historical exemplar memory of one client [M1.1]-[M1.3] (docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §2).

Life cycle at the boundary closing task t:
  offer(t, X, Y, rows)  the client's task-t training rows become candidates [M1.2]; ``rows`` = global row ids
                        (index into the first n_train rows of <class>.npy, from train_assign) -> sample id (c, row)
  availability()        n_avail[c]: candidate count for exposed classes, retained count otherwise
  apply(alloc, t)       keep alloc[c] per class (verified first; nothing is mutated if a check fails). Selection is
                        a prefix of a seeded permutation, so shrinking keeps nested subsets [M1.3]; evicted ids never
                        come back (ResurrectionError).
During local training:
  start_round(seed) + draw(n)   per-batch replay: n items from a cycling seeded permutation of the whole buffer
                                (class shares proportional to m_c); draws and repeats are counted [L.4].

Manifest: one entry per sample ever admitted, keyed (class, row): acquired (task), retained_through (last boundary
that kept it), evicted_at (task or None). Raw rows never leave this object except through draw() (local training)
and rows() (local evaluation / features). Numerical edge cases: capacity 0 is valid (empty memory).
"""

import numpy as np
import torch


class ResurrectionError(AssertionError):
    """A sample or class would (re)enter memory without genuine real exposure."""


class ExemplarMemory:
    def __init__(self, capacity, client_id, seed):
        if int(capacity) < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity, self.client_id, self.seed = int(capacity), int(client_id), int(seed)
        self.x, self.rid = {}, {}  # class -> rows [m, ...] (selection order), global row ids int64 [m]
        self.pool = None  # (task, {class: (rows, rids)}) between offer() and apply()
        self.manifest = {}  # (class, row) -> {"acquired", "retained_through", "evicted_at"}
        self.history = []  # per apply(): {task, kept, evicted, admitted}
        self._perm, self._pos, self._gen = None, 0, None
        self.draws = self.repeats = 0

    # ---------------------------------------------------------------- state
    def counts(self):
        return {c: int(len(v)) for c, v in sorted(self.rid.items()) if len(v)}

    def classes(self):
        return sorted(self.counts())

    def occupied(self):
        return int(sum(len(v) for v in self.rid.values()))

    def availability(self):
        """n_avail[c] [M1.2]: exposure in the closing task supersedes retained rows of the same class."""
        n = self.counts()
        if self.pool is not None:
            n.update({c: int(len(r)) for c, (_, r) in self.pool[1].items()})
        return dict(sorted(n.items()))

    # --------------------------------------------------------------- offer
    def offer(self, task, X, Y, rows):
        """Candidates of task ``task``: rows X [n, ...], labels Y [n], global row ids ``rows`` [n]. Copies X."""
        Y = torch.as_tensor(Y).long().view(-1)
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if not (len(X) == len(Y) == len(rows)):
            raise ValueError("X, Y and rows differ in length")
        pool = {}
        for c in torch.unique(Y).tolist():
            idx = (Y == c).nonzero().view(-1)
            r = rows[idx.numpy()]
            if len(np.unique(r)) != len(r):
                raise ValueError(f"duplicate row ids for class {c}")
            pool[int(c)] = (X[idx].clone(), r)
        self.pool = (int(task), pool)

    def discard_pool(self):
        self.pool = None

    def _order(self, task, c, n):
        return np.random.default_rng([self.seed, 7919, self.client_id, int(c), int(task)]).permutation(n)

    # --------------------------------------------------------------- apply
    def check(self, alloc, task):
        """Validate alloc {c: m} for the boundary closing ``task`` without mutating anything. Returns the
        normalised alloc. The server checks every client before the first irreversible commit (Codex R3 #4)."""
        alloc = {int(c): int(m) for c, m in alloc.items() if int(m) > 0}
        if any(m < 0 for m in alloc.values()) or sum(alloc.values()) > self.capacity:
            raise AssertionError(f"client {self.client_id}: allocation {sum(alloc.values())} exceeds capacity "
                                 f"{self.capacity}")
        ptask, pool = self.pool if self.pool is not None else (None, {})
        if ptask is not None and int(ptask) != int(task):
            raise AssertionError(f"pool of task {ptask} applied at boundary {task}")
        for c, m in alloc.items():
            if c not in pool and m > len(self.rid.get(c, ())):
                raise ResurrectionError(f"client {self.client_id}: class {c} asks {m} > "
                                        f"{len(self.rid.get(c, ()))} retained exemplars without new real exposure")
            if c in pool and m > len(pool[c][1]):
                raise AssertionError(f"client {self.client_id}: class {c} asks {m} > {len(pool[c][1])} candidates")
            if c in pool:  # an id with an eviction record never re-enters, not even when offered again [M1.3]
                live = set(self.rid.get(c, np.zeros(0, np.int64)).tolist())
                for r in pool[c][1][self._order(task, c, len(pool[c][1]))[:m]].tolist():
                    e = self.manifest.get((c, r))
                    if r not in live and e is not None and e["evicted_at"] is not None:
                        raise ResurrectionError(f"client {self.client_id}: class {c} row {r} was evicted at task "
                                                f"{e['evicted_at']} and cannot be re-admitted")
        return alloc

    def apply(self, alloc, task):
        """Commit alloc {c: m} at the boundary closing ``task``. Validates everything before mutating."""
        alloc = self.check(alloc, task)
        ptask, pool = self.pool if self.pool is not None else (None, {})
        rec = {"task": int(task), "kept": {}, "evicted": {}, "admitted": {}}
        new_x, new_rid = {}, {}
        for c in sorted(set(self.rid) | set(pool)):
            m = alloc.get(c, 0)
            old = self.rid.get(c, np.zeros(0, np.int64))
            if c in pool:
                rows, rids = pool[c]
                order = self._order(task, c, len(rids))[:m]
                keep_x, keep_r = rows[torch.as_tensor(order, dtype=torch.long)].clone(), rids[order]
                live = set(old.tolist())
                for r in keep_r.tolist():
                    if r not in live:  # new admission (check() rejected previously evicted ids)
                        self.manifest[(c, r)] = {"acquired": int(task), "retained_through": None, "evicted_at": None}
                rec["admitted"][c] = int(m)
            else:
                keep_x = self.x[c][:m].clone()  # clone: the evicted tail's storage is released
                keep_r = old[:m].copy()
            gone = sorted(set(old.tolist()) - set(keep_r.tolist()))
            for r in gone:
                self.manifest[(c, r)]["evicted_at"] = int(task)
            if gone:
                rec["evicted"][c] = len(gone)
            for r in keep_r.tolist():
                self.manifest[(c, r)]["retained_through"] = int(task)
            if m:
                new_x[c], new_rid[c] = keep_x, keep_r
                rec["kept"][c] = int(m)
        self.x, self.rid, self.pool = new_x, new_rid, None
        self.history.append(rec)
        self.verify()
        return rec

    def verify(self):
        """Invariants: occupancy <= capacity; every retained id is in the manifest and not evicted; ids unique."""
        assert self.occupied() <= self.capacity, "capacity exceeded"
        for c, r in self.rid.items():
            assert len(r) == len(self.x[c]) and len(set(r.tolist())) == len(r), f"class {c}: row/id mismatch"
            for row in r.tolist():
                e = self.manifest.get((c, row))
                if e is None or e["evicted_at"] is not None:
                    raise ResurrectionError(f"class {c} row {row}: retained without a live manifest entry")
        return True

    # -------------------------------------------------------------- replay [L.4]
    def start_round(self, seed):
        self._gen = torch.Generator().manual_seed(int(seed) % (2 ** 63))
        self._perm, self._pos, self._round_draws = None, 0, 0

    def draw(self, n):
        """n replay items (rows, labels) cycling seeded permutations of the whole buffer: within a round, an item
        repeats only after every retained exemplar was drawn once. (None, None) for an empty buffer or n == 0."""
        total = self.occupied()
        if n <= 0 or total == 0:
            return None, None
        if self._gen is None:
            raise AssertionError("start_round(seed) before draw()")
        cs = self.classes()
        flat_x = torch.cat([self.x[c] for c in cs])
        flat_y = torch.cat([torch.full((len(self.x[c]),), c, dtype=torch.long) for c in cs])
        idx = []
        while len(idx) < n:
            if self._perm is None or self._pos >= total:
                self._perm, self._pos = torch.randperm(total, generator=self._gen), 0
            take = min(n - len(idx), total - self._pos)
            idx.extend(self._perm[self._pos:self._pos + take].tolist())
            self._pos += take
        self.repeats += max(0, self._round_draws + n - max(total, self._round_draws))
        self._round_draws += n
        self.draws += n
        idx = torch.as_tensor(idx)
        return flat_x[idx], flat_y[idx]

    def rows(self, classes=None):
        """Retained rows and labels (optionally of some classes), for local evaluation / features only."""
        cs = [c for c in self.classes() if classes is None or c in set(classes)]
        if not cs:
            return None, None
        return torch.cat([self.x[c] for c in cs]), torch.cat([torch.full((len(self.x[c]),), c, dtype=torch.long)
                                                              for c in cs])

    # ---------------------------------------------------------- accounting
    def accounting(self):
        counts = self.counts()
        row_bytes = int(next(iter(self.x.values()))[0].numel() * next(iter(self.x.values())).element_size()) \
            if counts else 0
        return {"capacity": self.capacity, "occupied": self.occupied(), "unused": self.capacity - self.occupied(),
                "per_class": counts, "bytes_as_stored": int(self.occupied() * row_bytes),
                "evicted_total": int(sum(e["evicted_at"] is not None for e in self.manifest.values())),
                "replay_draws": int(self.draws), "replay_repeats": int(self.repeats)}

    def manifest_records(self):
        """JSON-able manifest (sample ids and provenance only, no pixel data)."""
        return [{"class": int(c), "row": int(r), **e} for (c, r), e in sorted(self.manifest.items())]

    # ------------------------------------------------------- serialization
    def state_dict(self):
        return {"capacity": self.capacity, "client_id": self.client_id, "seed": self.seed,
                "x": {c: v.clone() for c, v in self.x.items()}, "rid": {c: v.tolist() for c, v in self.rid.items()},
                "manifest": self.manifest_records(), "history": list(self.history)}

    @classmethod
    def from_state(cls, state):
        mem = cls(state["capacity"], state["client_id"], state["seed"])
        mem.x = {int(c): v.clone() for c, v in state["x"].items()}
        mem.rid = {int(c): np.asarray(v, dtype=np.int64) for c, v in state["rid"].items()}
        mem.manifest = {(e["class"], e["row"]): {k: e[k] for k in ("acquired", "retained_through", "evicted_at")}
                        for e in state["manifest"]}
        mem.history = list(state["history"])
        mem.verify()
        return mem
