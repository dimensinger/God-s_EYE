"""检查 beam search 找到的路径是否还原"""
import sys, re, cv2, numpy as np
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from engine.cube_state import CubeStateEngine
from engine.move_tables import MOVES

COLOR_NAMES = {0:'W',1:'Y',2:'G',3:'B',4:'R',5:'O',7:'·'}
COLOR_CN = {0:'白',1:'黄',2:'绿',3:'蓝',4:'红',5:'橙',7:'·'}

ALL_ACTIONS = ['U', "U'", 'D', "D'", 'R', "R'", 'L', "L'",
               'F', "F'", 'B', "B'", 'M', "M'", 'E', "E'", 'S', "S'", None]
SLICE_MOVE_RE = re.compile(r"^[EMSems]'?$")

def _resolve_slice(move):
    base = move[0].upper()
    is_prime = "'" in move
    if base == 'M':
        return (['R', "L'"], None) if not is_prime else (["L'", 'R'], None)
    elif base == 'E':
        return (['U', "D'"], None) if not is_prime else (['D', "U'"], None)
    elif base == 'S':
        return (["F'", 'B'], None) if not is_prime else (["B'", 'F'], None)
    raise ValueError(move)

def _build_single_perm(move_name):
    perm = list(range(54))
    cycles, is_180 = MOVES[move_name]
    if is_180:
        for a, b in cycles:
            perm[a], perm[b] = perm[b], perm[a]
    else:
        for a, b, c, d in cycles:
            oa, ob, oc, od = perm[a], perm[b], perm[c], perm[d]
            perm[b] = oa
            perm[c] = ob
            perm[d] = oc
            perm[a] = od
    return perm

def build_action_perms():
    perms = []
    for action in ALL_ACTIONS:
        if action is None:
            perms.append(tuple(range(54)))
            continue
        if SLICE_MOVE_RE.match(action):
            outer_moves, _ = _resolve_slice(action)
        else:
            outer_moves = [action]
        composed = list(range(54))
        for move in outer_moves:
            mp = _build_single_perm(move)
            composed = [composed[mp[i]] for i in range(54)]
        perms.append(tuple(composed))
    return perms

def apply_perm(facelets, act_idx, perms):
    p = perms[act_idx]
    return bytes(facelets[p[i]] for i in range(54))

def expand_scramble(scramble_str):
    expanded = []
    for token in scramble_str.split():
        m = re.match(r"^([UDLRFB])(2|)'?$", token)
        if not m:
            raise ValueError(f"未知动作: {token}")
        base, double = m.group(1), m.group(2)
        suffix = "'" if token.endswith("'") else ''
        move = base + suffix
        expanded.append(move)
        if double == '2':
            expanded.append(move)
    return expanded

# ── main ──
SOLVED = CubeStateEngine.solved().get_all_facelets()
perms = build_action_perms()
action_map = {str(a) if a is not None else 'None': i for i, a in enumerate(ALL_ACTIONS)}

# Scramble (from finaltest_scramble.md)
scramble = "L2 U B2 D' F2 D B2 D2 L' F' L B D2 F2 U' B2 D' F2 D'"
expanded = expand_scramble(scramble)
cur = bytes(range(54))
for move in expanded:
    cur = apply_perm(cur, action_map[move], perms)
s0_perm = np.array(list(cur), dtype=np.uint8)
S0_colors = [SOLVED[p] for p in s0_perm]

# Beam path from test3 result
path_str = "F F R R B L U' L U' D R' D D R D' B' D B D' B D B' D B D' B' F' D D F D F' D' F U' U D' R' D R D' R' D R S' D L D' L' D' B D F' D E' U R D R' D' R' B R R D' R' D' R D R' B' D'"
path = path_str.split()
print(f"Path length: {len(path)} moves, effective: {len([a for a in path if a != 'None'])}")

cur = bytes(s0_perm)
for move in path:
    if move == 'None':
        continue
    cur = apply_perm(cur, action_map[move], perms)
final_perm = np.array(list(cur), dtype=np.uint8)
final_colors = [SOLVED[p] for p in final_perm]

# Check vs solved state
n_match = sum(1 for a, b in zip(final_colors, SOLVED) if a == b)
print(f"\n与还原态一致: {n_match}/54")

# Face-by-face breakdown
faces = {'U':(0,9),'R':(9,18),'F':(18,27),'D':(27,36),'L':(36,45),'B':(45,54)}
for fname, (s, e) in faces.items():
    sl = list(SOLVED[s:e])
    fl = list(final_colors[s:e])
    match = sum(1 for a,b in zip(sl, fl) if a==b)
    bar = ''.join('✓' if a==b else COLOR_NAMES[a]+'→'+COLOR_NAMES[b] for a,b in zip(sl, fl) if a!=b)
    print(f"  {fname}: {match}/9  {bar}")

# Check total effective moves
eff = [a for a in path if a != 'None']
print(f"\nTotal effective moves: {len(eff)}")
print(f"Actions: {' '.join(eff)}")

# Draw unfolded net
from beam_core.visualizer import draw_unfolded_net
img = draw_unfolded_net(final_colors, title=f"Final ({n_match}/54): {' '.join(eff[:8])}...")
out = str(_ROOT / "Vedio_beam_search/output/test3/final_check.jpg")
cv2.imwrite(out, img)
print(f"\nSaved: {out}")
