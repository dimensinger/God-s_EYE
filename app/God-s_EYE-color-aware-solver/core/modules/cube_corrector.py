import numpy as np
from itertools import combinations, product

# Offsets and indices based on 3D model
CORNERS_IDX = [(27, 42, 53), (0, 36, 47), (17, 29, 51), (2, 11, 45), (24, 33, 44), (6, 18, 38), (15, 26, 35), (8, 9, 20)]
EDGES_IDX = [(39, 50), (28, 52), (1, 46), (14, 48), (30, 43), (3, 37), (16, 32), (5, 10), (21, 41), (25, 34), (7, 19), (12, 23)]
OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
CENTER_INDICES = {4, 13, 22, 31, 40, 49}
SOLVED_COLORS = (
    [0] * 9 +  # U
    [4] * 9 +  # R
    [2] * 9 +  # F
    [1] * 9 +  # D
    [5] * 9 +  # L
    [3] * 9    # B
)
EXPECTED_CORNER_SETS = [frozenset(SOLVED_COLORS[i] for i in idxs) for idxs in CORNERS_IDX]
EXPECTED_EDGE_SETS = [frozenset(SOLVED_COLORS[i] for i in idxs) for idxs in EDGES_IDX]

K_U, K_R, K_F, K_D, K_L, K_B = range(6)
COLOR_ID_TO_KOCIEMBA = {0: K_U, 4: K_R, 2: K_F, 1: K_D, 5: K_L, 3: K_B}
K_CORNER_FACELETS = [
    [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
    [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
]
K_EDGE_FACELETS = [
    [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
    [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
]
K_CORNER_COLORS = [
    [K_U, K_R, K_F], [K_U, K_F, K_L], [K_U, K_L, K_B], [K_U, K_B, K_R],
    [K_D, K_F, K_R], [K_D, K_L, K_F], [K_D, K_B, K_L], [K_D, K_R, K_B],
]
K_EDGE_COLORS = [
    [K_U, K_R], [K_U, K_F], [K_U, K_L], [K_U, K_B],
    [K_D, K_R], [K_D, K_F], [K_D, K_L], [K_D, K_B],
    [K_F, K_R], [K_F, K_L], [K_B, K_L], [K_B, K_R],
]

KOCIEMBA_TO_INTERNAL_FACELET = list(range(54))
for r in range(3):
    for c in range(3):
        KOCIEMBA_TO_INTERNAL_FACELET[27 + r * 3 + c] = 27 + (2 - r) * 3 + c

class CubeCorrector:
    @staticmethod
    def _to_kociemba_facelets(colors):
        """Convert internal U,R,F,D,L,B colors to Kociemba facelet orientation."""
        if len(colors) != 54:
            return None

        facelets = [None] * 54
        for i in range(9):
            facelets[i] = colors[i]
        for i in range(9, 27):
            facelets[i] = colors[i]
        # D face is reversed in hexahedron/frontend orientation.
        for r in range(3):
            for c in range(3):
                facelets[27 + r * 3 + c] = colors[27 + (2 - r) * 3 + c]
        for i in range(36, 54):
            facelets[i] = colors[i]

        try:
            return [COLOR_ID_TO_KOCIEMBA[int(c)] for c in facelets]
        except KeyError:
            return None

    @staticmethod
    def _parity(perm):
        swaps = 0
        for i in range(len(perm) - 1, 0, -1):
            for j in range(i - 1, -1, -1):
                if perm[j] > perm[i]:
                    swaps += 1
        return swaps % 2

    @staticmethod
    def verify_solvable(colors):
        """Full cubie legality check. Returns 0 when the cube is solvable."""
        facelets = CubeCorrector._to_kociemba_facelets(colors)
        if facelets is None:
            return -1

        counts = [0] * 6
        for c in facelets:
            counts[c] += 1
        if any(c != 9 for c in counts):
            return -1

        cp = [-1] * 8
        co = [0] * 8
        for pos in range(8):
            ori = None
            for o in range(3):
                c = facelets[K_CORNER_FACELETS[pos][o]]
                if c == K_U or c == K_D:
                    ori = o
                    break
            if ori is None:
                return -4

            col1 = facelets[K_CORNER_FACELETS[pos][(ori + 1) % 3]]
            col2 = facelets[K_CORNER_FACELETS[pos][(ori + 2) % 3]]
            for cubie in range(8):
                if col1 == K_CORNER_COLORS[cubie][1] and col2 == K_CORNER_COLORS[cubie][2]:
                    cp[pos] = cubie
                    co[pos] = ori % 3
                    break

        ep = [-1] * 12
        eo = [0] * 12
        for pos in range(12):
            c0 = facelets[K_EDGE_FACELETS[pos][0]]
            c1 = facelets[K_EDGE_FACELETS[pos][1]]
            for cubie in range(12):
                if c0 == K_EDGE_COLORS[cubie][0] and c1 == K_EDGE_COLORS[cubie][1]:
                    ep[pos] = cubie
                    eo[pos] = 0
                    break
                if c0 == K_EDGE_COLORS[cubie][1] and c1 == K_EDGE_COLORS[cubie][0]:
                    ep[pos] = cubie
                    eo[pos] = 1
                    break

        if sorted(ep) != list(range(12)):
            return -2
        if sum(eo) % 2 != 0:
            return -3
        if sorted(cp) != list(range(8)):
            return -4
        if sum(co) % 3 != 0:
            return -5
        if CubeCorrector._parity(ep) ^ CubeCorrector._parity(cp):
            return -6
        return 0

    @staticmethod
    def is_solvable_state(colors):
        return CubeCorrector.verify_solvable(colors) == 0

    @staticmethod
    def _cubie_issue_indices(colors):
        """Return non-center facelets that participate in duplicate/impossible cubies."""
        issue_indices = []

        def collect(cubies, expected_sets):
            actual_sets = [frozenset(colors[i] for i in idxs) for idxs in cubies]
            for idxs, c_set in zip(cubies, actual_sets):
                has_duplicate_color = len(c_set) < len(idxs)
                has_opposites = any(OPPOSITE.get(c) in c_set for c in c_set)
                wrong_piece = c_set not in expected_sets
                duplicate_piece = actual_sets.count(c_set) > 1
                if has_duplicate_color or has_opposites or wrong_piece or duplicate_piece:
                    issue_indices.extend(i for i in idxs if i not in CENTER_INDICES)

        collect(CORNERS_IDX, EXPECTED_CORNER_SETS)
        collect(EDGES_IDX, EXPECTED_EDGE_SETS)

        return list(dict.fromkeys(issue_indices))

    @staticmethod
    def _kociemba_cubie_issue_indices(colors):
        """Return internal facelet indices from invalid/duplicate Kociemba cubies."""
        facelets = CubeCorrector._to_kociemba_facelets(colors)
        if facelets is None:
            return [i for i in range(54) if i not in CENTER_INDICES]

        issue_k_indices = []

        def collect(cubies, expected_colors):
            actual_sets = []
            for facelet_indices in cubies:
                c_set = frozenset(facelets[i] for i in facelet_indices)
                actual_sets.append(c_set)

            expected_sets = [frozenset(item) for item in expected_colors]
            for facelet_indices, c_set in zip(cubies, actual_sets):
                wrong_piece = c_set not in expected_sets
                duplicate_piece = actual_sets.count(c_set) > 1
                if wrong_piece or duplicate_piece:
                    issue_k_indices.extend(facelet_indices)

        collect(K_CORNER_FACELETS, K_CORNER_COLORS)
        collect(K_EDGE_FACELETS, K_EDGE_COLORS)

        internal = []
        for k_idx in issue_k_indices:
            i = KOCIEMBA_TO_INTERNAL_FACELET[k_idx]
            if i not in CENTER_INDICES:
                internal.append(i)
        return list(dict.fromkeys(internal))

    @staticmethod
    def _try_pair_swaps(colors, confidences, candidates, verbose, color_costs=None):
        best = None
        best_cost = float("inf")

        for pos, i in enumerate(candidates):
            for j in candidates[pos + 1:]:
                if colors[i] == colors[j]:
                    continue

                test_colors = colors.copy()
                test_colors[i], test_colors[j] = test_colors[j], test_colors[i]

                if CubeCorrector.is_solvable_state(test_colors):
                    if color_costs is not None:
                        cost = float(color_costs[i, colors[j]]) + float(color_costs[j, colors[i]])
                    else:
                        cost = float(confidences[i]) + float(confidences[j])
                    if cost < best_cost:
                        best = (i, j, test_colors)
                        best_cost = cost

        if best is None:
            return None

        i, j, corrected = best
        if verbose:
            print(f"Found valid correction by swapping facelets: {i} <-> {j}")
        return corrected.tolist()

    @staticmethod
    def _state_cost(colors, confidences, color_costs=None):
        if color_costs is not None:
            return float(sum(color_costs[i, int(c)] for i, c in enumerate(colors)))

        # Without color costs, prefer touching lower-confidence facelets.
        return float(sum(confidences))

    @staticmethod
    def _swap_delta_cost(colors, i, j, color_costs=None):
        if color_costs is None:
            return 0.0

        before = float(color_costs[i, int(colors[i])] + color_costs[j, int(colors[j])])
        after = float(color_costs[i, int(colors[j])] + color_costs[j, int(colors[i])])
        return after - before

    @staticmethod
    def _search_best_solvable_swap(colors, confidences, changeable, color_costs=None):
        best = None
        best_cost = float("inf")
        solvable_candidates = 0

        for pos, i in enumerate(changeable):
            for j in changeable[pos + 1:]:
                if colors[i] == colors[j]:
                    continue

                test_colors = colors.copy()
                test_colors[i], test_colors[j] = test_colors[j], test_colors[i]

                if not CubeCorrector.is_solvable_state(test_colors):
                    continue

                solvable_candidates += 1
                cost = CubeCorrector._state_cost(test_colors, confidences, color_costs)
                if cost < best_cost:
                    best = {
                        "method": "pair_swap",
                        "indices": [int(i), int(j)],
                        "colors": test_colors,
                        "state_cost": float(cost),
                        "delta_cost": float(CubeCorrector._swap_delta_cost(colors, i, j, color_costs)),
                        "solvable_candidates": solvable_candidates,
                    }
                    best_cost = cost

        if best is not None:
            best["solvable_candidates"] = solvable_candidates
        return best

    @staticmethod
    def _search_balanced_red_orange_recolor(
        colors,
        confidences,
        color_costs=None,
        max_pairs=3,
        max_extra_candidates=8,
    ):
        red = 4
        orange = 5
        issue_indices = set(CubeCorrector._kociemba_cubie_issue_indices(colors.tolist()))

        red_orange = [
            i for i in range(54)
            if i not in CENTER_INDICES and int(colors[i]) in (red, orange)
        ]
        issue_red_orange = [i for i in red_orange if i in issue_indices]

        if color_costs is not None:
            by_ambiguity = sorted(
                red_orange,
                key=lambda i: abs(float(color_costs[i, red]) - float(color_costs[i, orange])),
            )
            candidates = list(dict.fromkeys(issue_red_orange + by_ambiguity[:max_extra_candidates]))
        else:
            candidates = issue_red_orange or red_orange

        red_candidates = [i for i in candidates if int(colors[i]) == red]
        orange_candidates = [i for i in candidates if int(colors[i]) == orange]
        max_pairs = min(max_pairs, len(red_candidates), len(orange_candidates))

        best = None
        best_cost = float("inf")
        solvable_candidates = 0

        for pair_count in range(1, max_pairs + 1):
            for reds_to_orange in combinations(red_candidates, pair_count):
                for oranges_to_red in combinations(orange_candidates, pair_count):
                    test_colors = colors.copy()
                    for idx in reds_to_orange:
                        test_colors[idx] = orange
                    for idx in oranges_to_red:
                        test_colors[idx] = red

                    if not CubeCorrector.is_solvable_state(test_colors):
                        continue

                    solvable_candidates += 1
                    cost = CubeCorrector._state_cost(test_colors, confidences, color_costs)
                    if cost < best_cost:
                        changed = [int(i) for i in reds_to_orange + oranges_to_red]
                        best = {
                            "method": "balanced_red_orange_recolor",
                            "indices": changed,
                            "colors": test_colors,
                            "pair_count": int(pair_count),
                            "issue_indices": [int(i) for i in sorted(issue_indices)],
                            "solvable_candidates": solvable_candidates,
                            "state_cost": float(cost),
                        }
                        best_cost = cost

        if best is not None:
            best["solvable_candidates"] = solvable_candidates
        return best

    @staticmethod
    def _color_choice_map(colors, candidate_indices, color_costs=None, top_n=3):
        choices = {}
        for idx in candidate_indices:
            current = int(colors[idx])
            if color_costs is None:
                ordered = list(range(6))
            else:
                ordered = [int(c) for c in np.argsort(color_costs[idx])[:top_n]]
                if current not in ordered:
                    ordered.append(current)

            alternatives = [c for c in ordered if c != current and 0 <= c < 6]
            if alternatives:
                choices[int(idx)] = alternatives
        return choices

    @staticmethod
    def _ambiguity_score(color_costs, idx):
        if color_costs is None:
            return 0.0
        ordered = np.sort(color_costs[idx])
        if len(ordered) < 2:
            return float("inf")
        return float(ordered[1] - ordered[0])

    @staticmethod
    def _search_balanced_cubie_recolor(
        colors,
        confidences,
        color_costs=None,
        max_changes=4,
        max_issue_candidates=14,
        max_extra_candidates=6,
        top_n=3,
    ):
        issue_indices = CubeCorrector._kociemba_cubie_issue_indices(colors.tolist())
        if not issue_indices:
            return None

        issue_indices = [i for i in issue_indices if i not in CENTER_INDICES]
        if color_costs is not None:
            issue_sorted = sorted(
                issue_indices,
                key=lambda i: CubeCorrector._ambiguity_score(color_costs, i),
            )
            global_ambiguous = sorted(
                [i for i in range(54) if i not in CENTER_INDICES],
                key=lambda i: CubeCorrector._ambiguity_score(color_costs, i),
            )
            candidates = list(
                dict.fromkeys(
                    issue_sorted[:max_issue_candidates]
                    + global_ambiguous[:max_extra_candidates]
                )
            )
        else:
            candidates = issue_indices[:max_issue_candidates]

        choice_map = CubeCorrector._color_choice_map(
            colors, candidates, color_costs=color_costs, top_n=top_n
        )
        candidates = list(choice_map.keys())
        if len(candidates) < 2:
            return None

        best = None
        best_cost = float("inf")
        solvable_candidates = 0
        target_counts = [9] * 6

        for change_count in range(2, min(max_changes, len(candidates)) + 1):
            for selected in combinations(candidates, change_count):
                alternatives = [choice_map[i] for i in selected]
                for replacement in product(*alternatives):
                    test_counts = [0] * 6
                    for c in colors:
                        ci = int(c)
                        if 0 <= ci < 6:
                            test_counts[ci] += 1

                    test_colors = colors.copy()
                    changed = False
                    for idx, new_color in zip(selected, replacement):
                        old_color = int(test_colors[idx])
                        if old_color == int(new_color):
                            continue
                        changed = True
                        if 0 <= old_color < 6:
                            test_counts[old_color] -= 1
                        test_counts[int(new_color)] += 1
                        test_colors[idx] = int(new_color)

                    if not changed or test_counts != target_counts:
                        continue
                    if not CubeCorrector.is_solvable_state(test_colors):
                        continue

                    solvable_candidates += 1
                    state_cost = CubeCorrector._state_cost(test_colors, confidences, color_costs)
                    change_penalty = 0.01 * change_count
                    cost = float(state_cost + change_penalty)
                    if cost < best_cost:
                        best = {
                            "method": "balanced_cubie_recolor",
                            "indices": [int(i) for i in selected],
                            "colors": test_colors,
                            "change_count": int(change_count),
                            "issue_indices": [int(i) for i in issue_indices],
                            "solvable_candidates": solvable_candidates,
                            "state_cost": float(state_cost),
                        }
                        best_cost = cost

        if best is not None:
            best["solvable_candidates"] = solvable_candidates
        return best

    @staticmethod
    def is_valid_state(colors):
        if len(colors) != 54:
            return False

        # 1. Check counts (exactly 9 of each color)
        counts = [0] * 6
        for c in colors:
            if c not in range(6):
                return False
            counts[c] += 1
        for c in counts:
            if c != 9: return False
            
        # 2. Check corners
        corner_sets = []
        for c1, c2, c3 in CORNERS_IDX:
            c_set = frozenset([colors[c1], colors[c2], colors[c3]])
            if len(c_set) < 3: return False
            for c in c_set:
                if OPPOSITE[c] in c_set: return False
            corner_sets.append(c_set)
        if len(set(corner_sets)) < 8: return False
        
        # 3. Check edges
        edge_sets = []
        for e1, e2 in EDGES_IDX:
            e_set = frozenset([colors[e1], colors[e2]])
            if len(e_set) < 2: return False
            for c in e_set:
                if OPPOSITE[c] in e_set: return False
            edge_sets.append(e_set)
        if len(set(edge_sets)) < 12: return False
        
        return True

    @staticmethod
    def correct(colors, confidences, max_k=4, verbose=True, color_costs=None, return_report=False):
        if CubeCorrector.is_solvable_state(colors):
            result = colors.copy()
            report = {
                "method": "already_solvable",
                "changed_indices": [],
                "verify_before": 0,
                "verify_after": 0,
            }
            return (result, report) if return_report else result
            
        colors = np.array(colors)
        confidences = np.array(confidences)
        verify_before = CubeCorrector.verify_solvable(colors.tolist())

        # Search all count-preserving pair swaps and keep the solvable state with
        # the lowest full-state visual cost. This resolves most red/orange swaps.
        all_changeable = [i for i in range(54) if i not in CENTER_INDICES]
        best_swap = CubeCorrector._search_best_solvable_swap(
            colors, confidences, all_changeable, color_costs=color_costs
        )
        if best_swap is not None:
            corrected = best_swap["colors"].tolist()
            changed = [i for i, (a, b) in enumerate(zip(colors.tolist(), corrected)) if a != b]
            report = {
                "method": best_swap["method"],
                "changed_indices": changed,
                "swap_indices": best_swap["indices"],
                "verify_before": int(verify_before),
                "verify_after": int(CubeCorrector.verify_solvable(corrected)),
                "solvable_candidates": int(best_swap["solvable_candidates"]),
                "state_cost": float(best_swap["state_cost"]),
                "delta_cost": float(best_swap["delta_cost"]),
            }
            if verbose:
                print(f"Found solvable correction by swapping facelets: {best_swap['indices']}")
            return (corrected, report) if return_report else corrected

        best_cubie = None
        if color_costs is not None:
            best_cubie = CubeCorrector._search_balanced_cubie_recolor(
                colors, confidences, color_costs=color_costs
            )
        if best_cubie is not None:
            corrected = best_cubie["colors"].tolist()
            changed = [i for i, (a, b) in enumerate(zip(colors.tolist(), corrected)) if a != b]
            report = {
                "method": best_cubie["method"],
                "changed_indices": changed,
                "verify_before": int(verify_before),
                "verify_after": int(CubeCorrector.verify_solvable(corrected)),
                "change_count": int(best_cubie["change_count"]),
                "issue_indices": best_cubie["issue_indices"],
                "solvable_candidates": int(best_cubie["solvable_candidates"]),
                "state_cost": float(best_cubie["state_cost"]),
            }
            if verbose:
                print(f"Found solvable cubie correction: {changed}")
            return (corrected, report) if return_report else corrected

        best_ro = CubeCorrector._search_balanced_red_orange_recolor(
            colors, confidences, color_costs=color_costs
        )
        if best_ro is not None:
            corrected = best_ro["colors"].tolist()
            changed = [i for i, (a, b) in enumerate(zip(colors.tolist(), corrected)) if a != b]
            report = {
                "method": best_ro["method"],
                "changed_indices": changed,
                "verify_before": int(verify_before),
                "verify_after": int(CubeCorrector.verify_solvable(corrected)),
                "pair_count": int(best_ro["pair_count"]),
                "issue_indices": best_ro["issue_indices"],
                "solvable_candidates": int(best_ro["solvable_candidates"]),
                "state_cost": float(best_ro["state_cost"]),
            }
            if verbose:
                print(f"Found solvable red/orange correction: {changed}")
            return (corrected, report) if return_report else corrected

        # Last resort: flip the lowest-confidence non-center facelets.
        changeable = all_changeable
        changeable.sort(key=lambda i: confidences[i])
        
        for k in range(1, max_k + 1):
            indices_to_change = changeable[:k]
            
            for new_colors in product(range(6), repeat=k):
                test_colors = colors.copy()
                for idx, nc in zip(indices_to_change, new_colors):
                    test_colors[idx] = nc
                
                if CubeCorrector.is_solvable_state(test_colors):
                    corrected = test_colors.tolist()
                    changed = [int(i) for i in indices_to_change]
                    report = {
                        "method": "low_confidence_recolor",
                        "changed_indices": changed,
                        "verify_before": int(verify_before),
                        "verify_after": int(CubeCorrector.verify_solvable(corrected)),
                    }
                    if verbose:
                        print(f"Found valid correction by changing {k} facelets! Indices: {indices_to_change}")
                    return (corrected, report) if return_report else corrected
                    
        if verbose:
            print("Could not find a valid correction within max_k.")
        unchanged = colors.tolist()
        report = {
            "method": "none",
            "changed_indices": [],
            "verify_before": int(verify_before),
            "verify_after": int(CubeCorrector.verify_solvable(unchanged)),
        }
        return (unchanged, report) if return_report else unchanged
