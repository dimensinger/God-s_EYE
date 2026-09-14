"""带记忆的自适应批量采样器.

两阶段调度:
  Phase 1 (冷启动粗扫): stride = max_gap, 均匀提取关键帧
  Phase 2 (等距填隙): 对 reliable_frames 之间的断层区间, 每区间取 N = gap//max_gap
                     个等距候选, 离锚点 >= min_dist 帧.

终止条件:
  正常: 所有 interval <= max_gap
  异常: 某 interval > max_gap 但无剩余未尝试帧 (attempted 已耗尽)
"""

from __future__ import annotations

from typing import List, Set, Tuple


class AdaptiveBatchSampler:
    def __init__(self, total_frames: int, max_gap: int, batch_size: int,
                 min_dist: int = 10):
        if total_frames < 1:
            raise ValueError(f"total_frames must be >= 1, got {total_frames}")
        if max_gap < 1:
            raise ValueError(f"max_gap must be >= 1, got {max_gap}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.total_frames = total_frames
        self.max_gap = max_gap
        self.batch_size = batch_size
        self.min_dist = min(min_dist, max_gap // 2)

        self.attempted_frames: Set[int] = set()
        self.reliable_frames: List[int] = []
        self._phase = "coarse"
        self._exhausted_gaps: List[Tuple[int, int]] = []

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def exhausted_gaps(self) -> List[Tuple[int, int]]:
        return list(self._exhausted_gaps)

    def get_next_batch(self) -> List[int]:
        if self._phase == "coarse":
            batch = self._coarse_batch()
            if not batch:
                self._phase = "gap_filling"
                batch = self._gap_filling_batch()
        else:
            batch = self._gap_filling_batch()
        self.attempted_frames.update(batch)
        return batch

    def update_results(self, frame_ids: List[int], is_reliable: List[bool]) -> None:
        for fid, reliable in zip(frame_ids, is_reliable):
            if reliable:
                self.reliable_frames.append(fid)
        self.attempted_frames.update(frame_ids)

    # ------------------------------------------------------------------
    # Phase 1
    # ------------------------------------------------------------------

    def _coarse_batch(self) -> List[int]:
        stride = self.max_gap
        candidates: List[int] = []
        fid = 0
        while fid < self.total_frames:
            if fid not in self.attempted_frames:
                candidates.append(fid)
            fid += stride
        return candidates[:self.batch_size]

    # ------------------------------------------------------------------
    # Phase 2
    # ------------------------------------------------------------------

    @staticmethod
    def _binary_order(n: int) -> List[int]:
        """返回 0..n-1 按二分优先级的索引序: 中值 → 四分位 → 八分位..."""
        if n <= 0:
            return []
        order: List[int] = []
        queue: List[Tuple[int, int]] = [(0, n - 1)]
        while queue:
            lo, hi = queue.pop(0)
            if lo > hi:
                continue
            mid = (lo + hi) // 2
            order.append(mid)
            queue.append((lo, mid - 1))
            queue.append((mid + 1, hi))
        return order

    def _build_gap_candidates(self) -> List[int]:
        """扫描所有断层，二分优先级排序后轮询取帧，到 batch_size 为止。"""
        anchors = sorted(set([0] + self.reliable_frames + [self.total_frames - 1]))
        self._exhausted_gaps = []

        # 每断层构建有序候选列表 (二分优先级排序)
        gap_queues: List[Tuple[Tuple[int, int], List[int]]] = []
        for left, right in zip(anchors, anchors[1:]):
            gap = right - left
            if gap <= self.max_gap:
                continue
            lo = left + self.min_dist
            hi = right - self.min_dist
            if lo >= hi:
                continue
            available = [
                fid for fid in range(lo, hi + 1)
                if fid not in self.attempted_frames
            ]
            if not available:
                self._exhausted_gaps.append((left, right))
                continue
            # 按二分优先级重排
            order = self._binary_order(len(available))
            ordered = [available[i] for i in order]
            gap_queues.append(((left, right), ordered))

        if not gap_queues:
            return []

        # 轮询: 每轮从每个断层各取 1 帧, 凑满 batch_size
        candidates: List[int] = []
        cursor = 0
        while len(candidates) < self.batch_size:
            added = False
            for _, ordered in gap_queues:
                if cursor < len(ordered):
                    candidates.append(ordered[cursor])
                    added = True
                    if len(candidates) >= self.batch_size:
                        break
            if not added:
                break  # 所有断层已耗尽
            cursor += 1

        return candidates

    def _gap_filling_batch(self) -> List[int]:
        candidates = self._build_gap_candidates()
        return candidates[:self.batch_size]
