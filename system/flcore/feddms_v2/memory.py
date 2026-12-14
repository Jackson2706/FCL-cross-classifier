"""Private historical exemplar memory of one client (FedDMS v2, docs/FedDMS_V2_MATHEMATICAL_FORMULATION.md §2).

Notation: m[c] = exemplars retained for class c, n[c] = currently available eligible real exemplars of c,
M = capacity. Life cycle per task t:

  offer(t, X, Y)       the client's current-task training rows become the *pool* (genuine real exposure);
  availability()       n[c]: pool size for exposed classes, retained count for historical classes;
  apply(alloc)         keep exactly alloc[c] exemplars per class, discard the pool. A historical class can
                       only shrink (m^{t+1}[c] <= m^t[c]); evicted exemplars are gone for good;
  replay(plan, seed)   seeded draws (with cycling) from the retained exemplars for one local round.

Within-class selection is deterministic seeded random (the same rule for every allocation policy). Retained
exemplars are kept in their selection order, so shrinking keeps a prefix (nested, deterministic).

Raw rows never leave this object except through ``replay`` (local training) and ``rows`` (local
evaluation). The memory holds copies: once evicted, nothing here can re-read them from the dataset.
"""

import numpy as np
import torch


class ResurrectionError(AssertionError):
    """A historical class would gain exemplars without genuine new real exposure."""


class ExemplarMemory:
    def __init__(self, capacity, client_id, seed, selection="random"):
        if int(capacity) < 0:
            raise ValueError("capacity must be >= 0")
        if selection != "random":
            # shortcut: herding is the planned optional comparison (spec §6); not implemented, never silently used
            raise NotImplementedError(f"exemplar selection {selection!r}: only 'random' is implemented")
        self.capacity, self.client_id, self.seed, self.selection = int(capacity), int(client_id), int(seed), selection
        self.x, self.ids = {}, {}  # class -> [m, ...] rows (selection order), [m] global row ids "t:i"
        self.pool = None  # (task, {class: (rows, ids)}) between offer() and apply()
        self.evicted = {}  # class -> set of ids evicted (never re-admitted without new exposure)
        self.history = []  # per apply(): {task, kept, evicted, admitted}

    # ---------------------------------------------------------------- state
    def counts(self):
        return {c: int(len(v)) for c, v in sorted(self.x.items()) if len(v)}

    def classes(self):
        return sorted(c for c, v in self.x.items() if len(v))

    def occupied(self):
        return int(sum(len(v) for v in self.x.values()))

    def availability(self):
        """n[c]: eligible real exemplars the client could keep at the coming allocation."""
        n = self.counts()
        if self.pool is not None:
            for c, (rows, _) in self.pool[1].items():
                n[c] = int(len(rows))  # exposure in this task replaces (and is a superset source of) old rows
        return dict(sorted(n.items()))

    # --------------------------------------------------------------- offer
    def offer(self, task, X, Y):
        """Current-task training rows (real exposure of task ``task``). Copies, so the dataset can go."""
        Y = torch.as_tensor(Y).long().view(-1)
        if len(Y) != len(X):
            raise ValueError("X and Y differ in length")
        pool = {}
        for c in torch.unique(Y).tolist():
            idx = (Y == c).nonzero().view(-1)
            pool[int(c)] = (X[idx].clone(), np.array([f"{task}:{int(i)}" for i in idx], dtype=object))
        self.pool = (int(task), pool)

    # --------------------------------------------------------------- apply
    def _order(self, task, c, n):
        rng = np.random.default_rng([self.seed, 7919, self.client_id, int(c), int(task)])
        return rng.permutation(n)

    def apply(self, alloc):
        """Keep alloc[c] exemplars of each class (classes absent from alloc: 0). Returns this step's record."""
        alloc = {int(c): int(m) for c, m in alloc.items() if int(m) > 0}
        if sum(alloc.values()) > self.capacity:
            raise AssertionError(f"client {self.client_id}: allocation {sum(alloc.values())} exceeds capacity {self.capacity}")
        avail = self.availability()
        task, pool = (self.pool if self.pool is not None else (None, {}))
        rec = {"task": task, "kept": {}, "evicted": {}, "admitted": {}}
        for c, m in alloc.items():
            if m > avail.get(c, 0):
                if c not in pool:
                    raise ResurrectionError(f"client {self.client_id}: class {c} asks {m} > {avail.get(c, 0)} retained "
                                            "exemplars without new real exposure")
                raise AssertionError(f"client {self.client_id}: class {c} asks {m} > {avail[c]} available")
        new_x, new_ids = {}, {}
        for c in sorted(set(self.x) | set(pool) | set(alloc)):
            m = alloc.get(c, 0)
            if c in pool:  # genuine exposure: select from the pool (old retained rows of c are superseded)
                rows, ids = pool[c]
                order = self._order(task, c, len(rows))[:m]
                keep_x, keep_ids = rows[torch.as_tensor(order, dtype=torch.long)], ids[order]
                old = set(self.ids.get(c, np.array([], dtype=object)).tolist())
                gone = old - set(keep_ids.tolist())
                rec["admitted"][c] = int(m)
            else:
                cur_x, cur_ids = self.x.get(c), self.ids.get(c, np.array([], dtype=object))
                if m > len(cur_ids):
                    raise ResurrectionError(f"class {c}: {m} > {len(cur_ids)} retained")
                keep_x = cur_x[:m] if cur_x is not None else None
                keep_ids = cur_ids[:m]
                gone = set(cur_ids[m:].tolist())
            bad = set(keep_ids.tolist()) & self.evicted.get(c, set())
            if bad and c not in pool:
                raise ResurrectionError(f"class {c}: evicted exemplars {sorted(bad)[:3]} re-admitted")
            if gone:
                self.evicted.setdefault(c, set()).update(gone)
                rec["evicted"][c] = len(gone)
            if m:
                new_x[c], new_ids[c] = keep_x, keep_ids
                rec["kept"][c] = int(m)
        self.x, self.ids, self.pool = new_x, new_ids, None
        assert self.occupied() <= self.capacity
        self.history.append(rec)
        return rec

    def discard_pool(self):
        """End of exposure without an allocation (e.g. the final task)."""
        self.pool = None

    # -------------------------------------------------------------- replay
    def replay(self, plan, seed):
        """Rows and labels for a replay plan [(class, count)]. Draws cycle through seeded permutations of
        the retained exemplars, so repeats appear only after every exemplar of the class was used once."""
        gen = torch.Generator().manual_seed(int(seed) % (2 ** 63))
        xs, ys = [], []
        for c, count in plan:
            rows = self.x.get(int(c))
            if rows is None or not len(rows):
                raise AssertionError(f"replay of class {c} without retained exemplars")
            reps = -(-int(count) // len(rows))
            idx = torch.cat([torch.randperm(len(rows), generator=gen) for _ in range(reps)])[:int(count)]
            xs.append(rows[idx])
            ys.append(torch.full((int(count),), int(c), dtype=torch.long))
        if not xs:
            return None, None
        return torch.cat(xs), torch.cat(ys)

    def rows(self, classes=None):
        """All retained rows (optionally of some classes), labels; for local evaluation only."""
        cs = [c for c in self.classes() if classes is None or c in classes]
        if not cs:
            return None, None
        return torch.cat([self.x[c] for c in cs]), torch.cat([torch.full((len(self.x[c]),), c, dtype=torch.long) for c in cs])

    # ---------------------------------------------------------- accounting
    def accounting(self):
        counts = self.counts()
        row_bytes = int(self.x[self.classes()[0]][0].numel() * self.x[self.classes()[0]].element_size()) if counts else 0
        unique = sum(len(set(self.ids[c].tolist())) for c in counts)
        return {"capacity": self.capacity, "occupied": self.occupied(), "unused": self.capacity - self.occupied(),
                "unique_exemplars": int(unique), "per_class": counts,
                "bytes_as_stored": int(self.occupied() * row_bytes),
                "evicted_total": int(sum(len(v) for v in self.evicted.values()))}

    # ------------------------------------------------------- serialization
    def state_dict(self):
        return {"capacity": self.capacity, "client_id": self.client_id, "seed": self.seed, "selection": self.selection,
                "x": {c: v.clone() for c, v in self.x.items()}, "ids": {c: list(v) for c, v in self.ids.items()},
                "evicted": {c: sorted(v) for c, v in self.evicted.items()}, "history": list(self.history)}

    @classmethod
    def from_state(cls, state):
        mem = cls(state["capacity"], state["client_id"], state["seed"], state["selection"])
        mem.x = {int(c): v.clone() for c, v in state["x"].items()}
        mem.ids = {int(c): np.array(v, dtype=object) for c, v in state["ids"].items()}
        mem.evicted = {int(c): set(v) for c, v in state["evicted"].items()}
        mem.history = list(state["history"])
        return mem
