"""Immutable per-phase row indices over one fixed pool; dicts only on exact requests."""
import numpy as np

class ColumnHypotheses:
    def __init__(self, columns, mask, raw):
        self.columns = columns
        self.rows = np.flatnonzero(mask)
        self.raw = raw
        values = raw[self.rows]
        self.lower = np.nextafter(values - 1e-10 * np.maximum(1., np.abs(values)), -np.inf)
        self.materialized = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        c = self.columns
        self.materialized += 1
        return dict(triangle=int(c['triangle'][row]), entry=int(c['entry'][row]),
                    member=int(c['member'][row]), family=int(c['family'][row]),
                    scale=float(c['scale'][row]), translation=c['translation'][row].tolist(),
                    raw_lower_bound=float(self.raw[row]), lower_bound=float(self.lower[i]))

    def heap_and_family_members(self):
        c, rows = self.columns, self.rows
        # Same Python scalar types, key order, phase and valid-pool ordinal as original.
        family = c['family'][rows].tolist()
        member = c['member'][rows].tolist()
        triangle = c['triangle'][rows].tolist()
        entry = c['entry'][rows].tolist()
        heap = [(lb, f, m, t, e, 0, i) for i, (lb, f, m, t, e) in
                enumerate(zip(self.lower.tolist(), family, member, triangle, entry))]
        families = {}
        for f, m in zip(family, member):
            families.setdefault(f, set()).add(m)
        return heap, families
