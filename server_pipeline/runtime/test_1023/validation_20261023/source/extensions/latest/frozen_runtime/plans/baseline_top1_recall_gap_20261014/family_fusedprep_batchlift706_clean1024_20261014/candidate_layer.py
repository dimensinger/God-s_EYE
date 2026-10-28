import heapq,time,types
import numpy as np
from angular_index import LEAVES,stable_keys
from packed_candidate_layer import select_fixed_pool as _compiled_select

def _captured_query(self, q, code, k=8, node_budget=200000, cell_budget=50000, entry_budget=200000):
    self._visited = []
    start = time.perf_counter()
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or (not 0 <= int(code) < 8):
        raise ValueError('Invalid query')
    code = int(code)
    if k < 1 or any((x < 0 for x in (node_budget, cell_budget, entry_budget))):
        raise ValueError('Invalid k or budget')
    root = code * LEAVES
    heap = []
    if self.offset[root + LEAVES] > self.offset[root]:
        heap = [(float(self.lower(q, [0, 0, 0], 64)), 0, 0, 0, 0, 0)]
    ids = np.empty(0, dtype=np.int64)
    dd = np.empty(0)
    tie = np.empty(0, dtype=np.uint64)
    nodes = cells = entries = 0
    reason = None
    while heap:
        if len(dd) >= k and heap[0][0] > dd[-1]:
            break
        if nodes >= node_budget:
            reason = 'node_budget'
            break
        lb, depth, prefix, b0, b1, b2 = heapq.heappop(heap)
        nodes += 1
        rem = 18 - 3 * depth
        lo = root + (prefix << rem)
        hi = lo + (1 << rem)
        beg = int(self.offset[lo])
        end = int(self.offset[hi])
        if depth == 6:
            if cells >= cell_budget:
                reason = 'cell_budget'
                heapq.heappush(heap, (lb, depth, prefix, b0, b1, b2))
                break
            cells += 1
            take = min(entry_budget - entries, end - beg)
            for a in range(beg, beg + take, 65536):
                z = min(a + 65536, beg + take)
                self._visited.append((a, z))
                rr = self.records[a:z]
                d = np.sum((rr['features'].astype(np.float64) - q) ** 2, axis=1)
                ts = stable_keys(rr)
                ids, dd, tie = self._merge(ids, dd, tie, np.arange(a, z, dtype=np.int64), d, ts, k)
            entries += take
            if take < end - beg:
                reason = 'entry_budget'
                heapq.heappush(heap, (lb, depth, prefix, b0, b1, b2))
                break
        else:
            extent = 64 >> depth + 1
            kids = np.arange(8, dtype=np.int64)
            bs = np.array([b0, b1, b2]) + np.stack((kids >> 2 & 1, kids >> 1 & 1, kids & 1), axis=1) * extent
            lbs = self.lower(q, bs, extent)
            for child in range(8):
                pre = prefix * 8 + child
                rr = 18 - 3 * (depth + 1)
                a = root + (pre << rr)
                z = a + (1 << rr)
                if self.offset[z] > self.offset[a] and (not (len(dd) >= k and lbs[child] > dd[-1])):
                    heapq.heappush(heap, (float(lbs[child]), depth + 1, int(pre), *map(int, bs[child])))
    return dict(ids=ids.tolist(), distances=np.sqrt(dd).tolist(), distance2=dd.tolist(), stable_keys=tie.tolist(), status='truncated' if reason else 'exact', reason=reason, nodes=nodes, cells=cells, entries=entries, seconds=time.perf_counter() - start, frontier_lb2=float(heap[0][0]) if heap else None)

def capture_grid(grid):
 from compiled_query import prepare
 return prepare(grid)

def select_fixed_pool(index,streams,obs,kinds,base,ns):
    return _compiled_select(index,streams,obs,kinds,base,ns,diagnostics=False)
