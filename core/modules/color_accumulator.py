import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.optimize import linear_sum_assignment
from core.types import FrameObservation
from core.utils.cube_model import BASE_POSITIONS
from core.modules.cube_corrector import CubeCorrector

# Constants
W, Y, G, B, R, O = 0, 1, 2, 3, 4, 5
UNKNOWN = 7
COLOR_ORDER = [W, Y, G, B, R, O]
CENTER_INDICES = [4, 13, 22, 31, 40, 49]
# Facelet array order is U, R, F, D, L, B.
STANDARD_CENTER_COLORS = [W, R, G, Y, O, B]
MIN_SAMPLES_PER_FACELET = 3
FACE_SLICES = {
    "U": range(0, 9),
    "R": range(9, 18),
    "F": range(18, 27),
    "D": range(27, 36),
    "L": range(36, 45),
    "B": range(45, 54),
}

def _build_std_lab_palette() -> Dict[int, np.ndarray]:
    """CIELAB palette derived from WCA standard RGB values."""
    wca_bgr = {
        W: np.array([232.0, 223.0, 223.0], dtype=np.float32),
        Y: np.array([  9.0, 227.0, 233.0], dtype=np.float32),
        G: np.array([ 27.0, 165.0,  72.0], dtype=np.float32),
        B: np.array([167.0,  90.0,  44.0], dtype=np.float32),
        R: np.array([ 42.0,  45.0, 207.0], dtype=np.float32),
        O: np.array([ 33.0,  84.0, 255.0], dtype=np.float32),
    }
    palette: Dict[int, np.ndarray] = {}
    import cv2
    for cid, bgr in wca_bgr.items():
        img = bgr.reshape(1, 1, 3) / 255.0
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).reshape(3)
        palette[cid] = lab
    return palette

STD_LAB_PALETTE = _build_std_lab_palette()
LAB_WEIGHTS = np.array([0.5, 1.0, 1.0], dtype=np.float32)
WCA_REGULARIZATION = 0.75

HEX_MAP = {
    W: '#FFFFFF',
    Y: '#FFD500',
    G: '#009E60',
    B: '#0051BA',
    R: '#C41E3A',
    O: '#FF5800',
    UNKNOWN: '#000000'
}

class TemporalColorAccumulator:
    """Milestone 5: Temporal Color Accumulator
    
    Aggregates LAB samples from all frames, clusters them into 6 centers,
    and assigns exact 9 facelets to each color using Hungarian assignment.
    """

    def __init__(self):
        self.facelet_samples = {i: [] for i in range(54)}
        self.final_state_data = None
        self.last_completion_status = {
            "coverage_ready": False,
            "center_alignment_passed": False,
            "physics_valid_after_correction": False,
        }

    def _align_to_accumulated(self, obs_lab: np.ndarray, obs_vis: np.ndarray) -> np.ndarray:
        import numpy as np
        from core.utils.cube_model import BASE_POSITIONS
        
        # Calculate current medians
        current_medians = {}
        for i in range(54):
            if len(self.facelet_samples[i]) > 0:
                labs = [x[0] for x in self.facelet_samples[i]]
                current_medians[i] = np.median(labs, axis=0)
        
        if len(current_medians) == 0:
            return np.eye(3) # No accumulated data yet, trust geometry
            
        normals = [
            np.array([0, 0, 1]),   # U: +Z
            np.array([0, 1, 0]),   # R: +Y
            np.array([1, 0, 0]),   # F: +X
            np.array([0, 0, -1]),  # D: -Z
            np.array([0, -1, 0]),  # L: -Y
            np.array([-1, 0, 0])   # B: -X
        ]
        syms = []
        for nx in normals:
            for ny in normals:
                if np.abs(np.dot(nx, ny)) < 1e-5:
                    nz = np.cross(nx, ny)
                    R_mat = np.vstack([nx, ny, nz]).T
                    if np.linalg.det(R_mat) > 0:
                        syms.append(R_mat)
                        
        best_cost = float('inf')
        best_sym = np.eye(3)
        best_overlap = 0
        
        for R_mat in syms:
            # Vectorized mapping
            p_orig_all = BASE_POSITIONS @ R_mat  # shape (54, 3). Note: R_mat.T @ p <=> p.T @ R_mat
            # Compute distances for all i to all j
            # diffs = BASE_POSITIONS[:, None, :] - p_orig_all[None, :, :]
            # shape: (54, 54, 3)
            diffs = BASE_POSITIONS[:, np.newaxis, :] - p_orig_all[np.newaxis, :, :]
            dists = np.sum(diffs ** 2, axis=2) # (54, 54)
            mapping = np.argmin(dists, axis=0) # mapping[i] is j
            
            cost = 0.0
            overlap = 0
            for i, j in enumerate(mapping):
                if i not in current_medians:
                    continue
                if obs_vis[j]:
                    overlap += 1
                    diff = obs_lab[j] - current_medians[i]
                    cost += np.sum(diff ** 2)
                    
            if overlap > 0:
                avg_cost = cost / overlap
                avg_cost -= overlap * 0.1 
                if avg_cost < best_cost:
                    best_cost = avg_cost
                    best_sym = R_mat
                    best_overlap = overlap
                    
        if best_overlap == 0:
            return np.eye(3)
        return best_sym

    def add_observation(self, obs):
        if not hasattr(obs, 'facelet_lab') or obs.facelet_vis_mask is None:
            return
            
        import numpy as np
        from core.utils.cube_model import BASE_POSITIONS
        
        # Match to accumulated history
        R_best = self._align_to_accumulated(obs.facelet_lab, obs.facelet_vis_mask)
        
        # Vectorized mapping
        p_orig_all = BASE_POSITIONS @ R_best
        diffs = BASE_POSITIONS[:, np.newaxis, :] - p_orig_all[np.newaxis, :, :]
        dists = np.sum(diffs ** 2, axis=2)
        mapping = np.argmin(dists, axis=0)
        
        for i, j in enumerate(mapping):
            if obs.facelet_vis_mask[j]:
                self.facelet_samples[i].append((obs.facelet_lab[j], obs.facelet_confidences[j]))

    def is_complete(self) -> bool:
        # Check if we have enough samples for every facelet
        sample_counts = [len(self.facelet_samples[i]) for i in range(54)]
        coverage_ready = all(c >= MIN_SAMPLES_PER_FACELET for c in sample_counts)
        self.last_completion_status = {
            "coverage_ready": coverage_ready,
            "min_sample_count": int(min(sample_counts)),
            "center_alignment_passed": False,
            "physics_valid_after_correction": False,
        }

        if not coverage_ready:
            return False

        try:
            candidate = self.process_current_state()
        except Exception:
            return False

        checks = candidate.get("completion_checks", {})
        center_ok = bool(checks.get("center_alignment_passed", False))
        physics_ok = bool(checks.get("physics_valid_after_correction", False))
        self.last_completion_status = checks

        if center_ok and physics_ok:
            self.final_state_data = candidate
            return True

        self.final_state_data = None
        return False

    def _consolidate_samples(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
        consolidated_lab = np.zeros((54, 3), dtype=np.float32)
        consolidated_vis = np.zeros(54, dtype=bool)
        consolidated_conf = np.zeros(54, dtype=np.float32)
        sample_counts = [0] * 54

        for i in range(54):
            samples = self.facelet_samples[i]
            sample_counts[i] = len(samples)
            if len(samples) > 0:
                labs = np.array([s[0] for s in samples])
                confs = np.array([s[1] for s in samples])
                consolidated_lab[i] = np.median(labs, axis=0)
                consolidated_conf[i] = np.mean(confs)
                consolidated_vis[i] = True

        return consolidated_lab, consolidated_vis, consolidated_conf, sample_counts

    def coverage_report(self) -> Dict:
        sample_counts = [len(self.facelet_samples[i]) for i in range(54)]
        by_face = {}
        for face, indices in FACE_SLICES.items():
            counts = [sample_counts[i] for i in indices]
            by_face[face] = {
                "covered": int(sum(1 for c in counts if c > 0)),
                "ready": int(sum(1 for c in counts if c >= MIN_SAMPLES_PER_FACELET)),
                "min_samples": int(min(counts)),
                "max_samples": int(max(counts)),
                "total_samples": int(sum(counts)),
                "counts": [int(c) for c in counts],
            }
        return {
            "min_samples": int(min(sample_counts)),
            "covered_facelets": int(sum(1 for c in sample_counts if c > 0)),
            "ready_facelets": int(sum(1 for c in sample_counts if c >= MIN_SAMPLES_PER_FACELET)),
            "required_per_facelet": int(MIN_SAMPLES_PER_FACELET),
            "by_face": by_face,
        }

    def _align_consolidated_state(
        self,
        consolidated_lab: np.ndarray,
        consolidated_vis: np.ndarray,
        consolidated_conf: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        R_best = self._find_best_orientation(consolidated_lab, consolidated_vis)

        aligned_lab = np.zeros_like(consolidated_lab)
        aligned_vis = np.zeros_like(consolidated_vis)
        aligned_conf = np.zeros_like(consolidated_conf)

        from core.utils.cube_model import BASE_POSITIONS
        for i in range(54):
            p_orig = R_best.T @ BASE_POSITIONS[i]
            diffs = BASE_POSITIONS - p_orig
            dists = np.sum(diffs ** 2, axis=1)
            j = int(np.argmin(dists))
            aligned_lab[i] = consolidated_lab[j]
            aligned_vis[i] = consolidated_vis[j]
            aligned_conf[i] = consolidated_conf[j]

        return aligned_lab, aligned_vis, aligned_conf

    def _classify_with_learned_centers(
        self,
        facelets_lab: np.ndarray,
        learned_centers: np.ndarray,
        cluster_to_color_id: np.ndarray,
    ) -> Tuple[List[int], List[float]]:
        diff = (facelets_lab[:, None, :] - learned_centers[None, :, :]) * LAB_WEIGHTS
        costs = np.sum(diff ** 2, axis=2)
        order = np.argsort(costs, axis=1)

        colors = []
        margins = []
        for i in range(facelets_lab.shape[0]):
            best_cluster = int(order[i, 0])
            colors.append(int(cluster_to_color_id[best_cluster]))
            if costs.shape[1] > 1:
                margin = float(costs[i, order[i, 1]] - costs[i, order[i, 0]])
            else:
                margin = 0.0
            margins.append(margin)

        return colors, margins

    def _center_alignment_status(
        self,
        aligned_lab: np.ndarray,
        aligned_vis: np.ndarray,
        learned_centers: np.ndarray,
        cluster_to_color_id: np.ndarray,
    ) -> Dict:
        center_lab = aligned_lab[CENTER_INDICES]
        center_vis = aligned_vis[CENTER_INDICES]
        observed, margins = self._classify_with_learned_centers(
            center_lab, learned_centers, cluster_to_color_id
        )
        expected = [int(c) for c in STANDARD_CENTER_COLORS]
        passed = bool(np.all(center_vis) and observed == expected)

        return {
            "passed": passed,
            "expected": expected,
            "observed": observed,
            "visible": [bool(v) for v in center_vis],
            "margins": [float(m) for m in margins],
        }

    def _facelet_color_costs(
        self,
        facelets_lab: np.ndarray,
        confidences: np.ndarray,
        learned_centers: np.ndarray,
        cluster_to_color_id: np.ndarray,
    ) -> np.ndarray:
        costs = np.full((54, 6), 1e9, dtype=np.float64)

        for cluster_idx, color_id in enumerate(cluster_to_color_id):
            conf_penalty = 1.0 / (np.maximum(confidences, 0.0) + 1e-5)
            diff = (facelets_lab - learned_centers[cluster_idx]) * LAB_WEIGHTS
            costs[:, int(color_id)] = np.sum(diff ** 2, axis=1) * conf_penalty

        return costs

    def _fill_unknowns_by_color_counts(
        self,
        colors: List[int],
        color_costs: np.ndarray,
    ) -> Tuple[List[int], Dict]:
        filled = list(colors)
        unknown_indices = [i for i, c in enumerate(filled) if c == UNKNOWN]
        counts = {cid: int(sum(1 for c in filled if c == cid)) for cid in COLOR_ORDER}
        missing_colors = []
        for cid in COLOR_ORDER:
            deficit = 9 - counts[cid]
            if deficit > 0:
                missing_colors.extend([cid] * deficit)

        report = {
            "method": "none",
            "changed_indices": [],
            "unknown_count_before": len(unknown_indices),
            "missing_colors": [int(c) for c in missing_colors],
        }

        if not unknown_indices:
            return filled, report
        if len(unknown_indices) != len(missing_colors):
            report["method"] = "skipped_count_mismatch"
            return filled, report

        if len(unknown_indices) == 1:
            filled[unknown_indices[0]] = int(missing_colors[0])
            report["method"] = "single_missing_color"
            report["changed_indices"] = [int(unknown_indices[0])]
            return filled, report

        cost = np.zeros((len(unknown_indices), len(missing_colors)), dtype=np.float64)
        for r, idx in enumerate(unknown_indices):
            for c, color_id in enumerate(missing_colors):
                cost[r, c] = color_costs[idx, int(color_id)]

        rows, cols = linear_sum_assignment(cost)
        changed = []
        for r, c in zip(rows, cols):
            idx = int(unknown_indices[r])
            filled[idx] = int(missing_colors[c])
            changed.append(idx)

        report["method"] = "hungarian_missing_colors"
        report["changed_indices"] = changed
        return filled, report

    def process_current_state(self) -> Dict:
        """Process accumulated samples to generate the final cube state."""
        # Compute a robust representative LAB value for each facelet
        consolidated_lab, consolidated_vis, consolidated_conf, sample_counts = self._consolidate_samples()

        # 3. Spatial Alignment (Align the final history-consistent cube to WCA standard)
        aligned_lab, aligned_vis, aligned_conf = self._align_consolidated_state(
            consolidated_lab, consolidated_vis, consolidated_conf
        )

        # 4. Cluster all aligned facelet colors
        learned_centers, cluster_to_color_id = self._cluster_facelet_colors(
            aligned_lab, aligned_vis
        )

        center_alignment = self._center_alignment_status(
            aligned_lab, aligned_vis, learned_centers, cluster_to_color_id
        )

        # 5. Global 48x48 Hungarian Assignment (Centers fixed)
        final_colors = self._global_color_assignment(
            aligned_lab, aligned_vis, aligned_conf,
            learned_centers, cluster_to_color_id
        )

        color_costs = self._facelet_color_costs(
            aligned_lab, aligned_conf, learned_centers, cluster_to_color_id
        )
        count_filled_colors, count_fill_report = self._fill_unknowns_by_color_counts(
            final_colors, color_costs
        )

        physics_valid_before = CubeCorrector.is_solvable_state(count_filled_colors)
        corrected_colors, correction_report = CubeCorrector.correct(
            count_filled_colors,
            aligned_conf,
            max_k=4,
            verbose=False,
            color_costs=color_costs,
            return_report=True,
        )
        physics_valid_after = CubeCorrector.is_solvable_state(corrected_colors)

        # 6. Build Bitboard State & Hexahedron State
        bitboard = self._build_bitboard(corrected_colors, 0.0, 0.0)
        hexahedron_state = self._build_hexahedron_state(corrected_colors)

        completion_checks = {
            "coverage_ready": bool(all(c >= MIN_SAMPLES_PER_FACELET for c in sample_counts)),
            "min_sample_count": int(min(sample_counts)),
            "center_alignment_passed": bool(center_alignment["passed"]),
            "physics_valid_before_correction": bool(physics_valid_before),
            "physics_valid_after_correction": bool(physics_valid_after),
            "corrected_facelet_count": int(
                sum(1 for a, b in zip(final_colors, corrected_colors) if a != b)
            ),
            "unknown_count_before_fill": int(count_fill_report["unknown_count_before"]),
            "count_fill_method": count_fill_report["method"],
            "count_filled_facelet_count": int(len(count_fill_report["changed_indices"])),
            "correction_method": correction_report.get("method"),
        }
        completion_checks["is_complete"] = bool(
            completion_checks["coverage_ready"]
            and completion_checks["center_alignment_passed"]
            and completion_checks["physics_valid_after_correction"]
        )
        
        return {
            "hexahedron_state": hexahedron_state,
            "cube_state": bitboard,
            "final_colors": corrected_colors,
            "raw_final_colors": final_colors,
            "count_filled_colors": count_filled_colors,
            "count_fill_report": count_fill_report,
            "sample_counts": [int(c) for c in sample_counts],
            "coverage": self.coverage_report(),
            "center_alignment": center_alignment,
            "completion_checks": completion_checks,
            "correction_report": correction_report,
            "learned_centers": {int(cid): center.tolist() for cid, center in zip(cluster_to_color_id, learned_centers)}
        }

    def _find_best_orientation(self, facelets_lab: np.ndarray, vis_mask: np.ndarray) -> np.ndarray:
        """Find the rotation matrix out of 24 symmetries that best aligns centers to WCA standard."""
        from core.utils.cube_model import BASE_POSITIONS
        normals = [
            np.array([0, 0, 1]),   # U: +Z
            np.array([0, 1, 0]),   # R: +Y
            np.array([1, 0, 0]),   # F: +X
            np.array([0, 0, -1]),  # D: -Z
            np.array([0, -1, 0]),  # L: -Y
            np.array([-1, 0, 0])   # B: -X
        ]
        syms = []
        for nx in normals:
            for ny in normals:
                if np.abs(np.dot(nx, ny)) < 1e-5:
                    nz = np.cross(nx, ny)
                    R_mat = np.vstack([nx, ny, nz]).T
                    if np.linalg.det(R_mat) > 0:
                        syms.append(R_mat)
                        
        best_cost = float('inf')
        best_sym = np.eye(3)
        
        for R_mat in syms:
            cost = 0.0
            for i, std_c in enumerate(STANDARD_CENTER_COLORS):
                p_std = BASE_POSITIONS[CENTER_INDICES[i]]
                p_orig = R_mat.T @ p_std
                
                diffs = BASE_POSITIONS - p_orig
                dists = np.sum(diffs ** 2, axis=1)
                j = int(np.argmin(dists))
                
                if vis_mask[j]:
                    diff = (facelets_lab[j] - STD_LAB_PALETTE[std_c]) * LAB_WEIGHTS
                    cost += np.sum(diff ** 2)
                else:
                    cost += 10000.0 # Penalty for invisible center
                    
            if cost < best_cost:
                best_cost = cost
                best_sym = R_mat
                
        return best_sym



    def _cluster_facelet_colors(
        self, facelets_lab: np.ndarray, vis_mask: np.ndarray, max_iter: int = 30, tol: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """K-means K=6 initialized with WCA colors, then mapped back to WCA."""
        palette_arr = np.array([STD_LAB_PALETTE[cid] for cid in COLOR_ORDER], dtype=np.float32)
        visible_indices = np.where(vis_mask)[0]

        if len(visible_indices) == 0:
            return palette_arr.copy(), np.array(COLOR_ORDER, dtype=int)

        data = facelets_lab[visible_indices].astype(np.float32)
        centers = palette_arr.copy()

        for _ in range(max_iter):
            diffs = data[:, None, :] - centers[None, :, :]
            dists_sq = np.sum((diffs * LAB_WEIGHTS) ** 2, axis=2)
            labels = np.argmin(dists_sq, axis=1)

            new_centers = centers.copy()
            for c in range(6):
                sel = labels == c
                if sel.sum() > 0:
                    median_color = np.median(data[sel], axis=0)
                    new_centers[c] = (
                        WCA_REGULARIZATION * median_color
                        + (1.0 - WCA_REGULARIZATION) * palette_arr[c]
                    )

            if np.max(np.abs(new_centers - centers)) < tol:
                centers = new_centers
                break
            centers = new_centers

        # 6x6 Hungarian mapping to standard colors
        diff = (centers[:, None, :] - palette_arr[None, :, :]) * LAB_WEIGHTS
        cost_6x6 = np.sum(diff ** 2, axis=2)
        row_ind, col_ind = linear_sum_assignment(cost_6x6)
        cluster_to_color_id = np.empty(6, dtype=int)
        for r, c in zip(row_ind, col_ind):
            cluster_to_color_id[r] = COLOR_ORDER[c]

        return centers, cluster_to_color_id

    def _global_color_assignment(
        self, facelets_lab: np.ndarray, vis_mask: np.ndarray, confidences: np.ndarray,
        learned_centers: np.ndarray, cluster_to_color_id: np.ndarray
    ) -> List[int]:
        """Fix centers, use 48x48 Hungarian for edges/corners."""
        assigned = [UNKNOWN] * 54
        
        # --- 1. Hardcode Centers ---
        for i, c_idx in enumerate(CENTER_INDICES):
            assigned[c_idx] = STANDARD_CENTER_COLORS[i]
            
        # --- 2. Assign Others (48x48) ---
        other_indices = [i for i in range(54) if i not in CENTER_INDICES]
        vis_others = [i for i in other_indices if vis_mask[i]]
        
        if len(vis_others) > 0:
            other_cost = np.zeros((len(vis_others), 6), dtype=np.float64)
            for i, fidx in enumerate(vis_others):
                conf = max(float(confidences[fidx]), 0.0)
                penalty = 1.0 / (conf + 1e-5)
                diff = (facelets_lab[fidx] - learned_centers) * LAB_WEIGHTS
                other_cost[i] = np.sum(diff ** 2, axis=1) * penalty
                
            col_segments = []
            col_color_map = []
            for ci in range(6):
                cid = int(cluster_to_color_id[ci])
                # Each color can be assigned exactly 8 times to non-centers
                col_segments.append(np.tile(other_cost[:, ci:ci + 1], (1, 8)))
                col_color_map.extend([cid] * 8)
                
            expanded_o = np.concatenate(col_segments, axis=1)
            if len(vis_others) < 48:
                pad = np.full((48 - len(vis_others), 48), 1e6)
                expanded_o = np.vstack([expanded_o, pad])
                
            row_o, col_o = linear_sum_assignment(expanded_o)
            for r, c in zip(row_o, col_o):
                if r < len(vis_others):
                    assigned[vis_others[r]] = col_color_map[c]

        return assigned

    def _build_bitboard(self, colors: List[int], theta1_deg: float, theta2_deg: float) -> Dict:
        """Encode 54 colors into 3 uint64 registers + thetas."""
        state_1 = state_2 = state_3 = 0

        def _set(reg: int, index: int, color: int) -> int:
            shift = index * 3
            bits = (color & 0b111) << shift
            mask = ~(0b111 << shift)
            return (reg & mask) | bits

        for i, c in enumerate(colors):
            if i <= 20:
                state_1 = _set(state_1, i, c)
            elif i <= 41:
                state_2 = _set(state_2, i - 21, c)
            else:
                state_3 = _set(state_3, i - 42, c)

        return {
            'state_1': state_1, 'state_2': state_2, 'state_3': state_3,
            'thetas': [float(theta1_deg), float(theta2_deg), 0.0, 0.0, 0.0, 0.0],
        }

    def _build_hexahedron_state(self, colors: List[int]) -> Dict[str, List[List[str]]]:
        """Convert 54 color IDs to a dictionary of 3x3 HEX code matrices for the 6 faces.
        
        Offsets in colors array:
        U: 0-8
        R: 9-17
        F: 18-26
        D: 27-35 (Note: Rows are reversed to match the 3D model UI unwrapping)
        L: 36-44
        B: 45-53
        """
        def get_face_matrix(start_idx: int, reverse_rows: bool = False) -> List[List[str]]:
            matrix = []
            for r in range(3):
                row_idx = 2 - r if reverse_rows else r
                row = []
                for c in range(3):
                    idx = start_idx + row_idx * 3 + c
                    row.append(HEX_MAP.get(colors[idx], '#000000'))
                matrix.append(row)
            return matrix

        return {
            'U': get_face_matrix(0),
            'R': get_face_matrix(9),
            'F': get_face_matrix(18),
            'D': get_face_matrix(27, reverse_rows=True),
            'L': get_face_matrix(36),
            'B': get_face_matrix(45)
        }
