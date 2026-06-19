"""
Precomputed permutation cycles for all 18 Rubik's cube moves.

Convention: 4-cycle (a, b, c, d) means new[b]=old[a], new[c]=old[b], new[d]=old[c], new[a]=old[d].
            2-cycle (a, b) means swap: new[b]=old[a], new[a]=old[b].

Facelet index layout:
  U(0-8), R(9-17), F(18-26), D(27-35), L(36-44), B(45-53)

Each face stored in row-major order as viewed from outside:
  U (from above):   row0=adj-B, row2=adj-F
                    0  1  2
                    3  4  5
                    6  7  8

  R (from right):   row0=adj-U, col0=front, col2=back
                    9  10 11
                    12 13 14
                    15 16 17

  F (from front):   row0=adj-U
                    18 19 20
                    21 22 23
                    24 25 26

  D (from below):   row0=adj-F, row2=adj-B
                    27 28 29
                    30 31 32
                    33 34 35

  L (from left):    row0=adj-U, col0=back, col2=front
                    36 37 38
                    39 40 41
                    42 43 44

  B (from behind):  row0=adj-U, col0=cube-right (UBR side), col2=cube-left (UBL side)
                    45 46 47
                    48 49 50
                    51 52 53

Named positions:
  U: UBL=0, UB=1, UBR=2, UL=3, UC=4, UR=5, UFL=6, UF=7, UFR=8
  R: UFR=9, UR=10, UBR=11, FR=12, RC=13, BR=14, DFR=15, DR=16, DBR=17
  F: UFL=18, UF=19, UFR=20, FL=21, FC=22, FR=23, DFL=24, DF=25, DFR=26
  D: DFL=27, DF=28, DFR=29, DL=30, DC=31, DR=32, DBL=33, DB=34, DBR=35
  L: UBL=36, UL=37, UFL=38, BL=39, LC=40, FL=41, DBL=42, DL=43, DFL=44
  B: UBR=45, UB=46, UBL=47, RB=48, BC=49, LB=50, DBR=51, DB=52, DBL=53

Rotation convention: each move is CW when viewed from outside the named face.
Ring transformations per face:
  U CW: B→R→F→L (top layer)       | U CCW: L→F→R→B
  D CW: B→L→F→R (from below)      | D CCW: R→F→L→B
  R CW: U→B→D→F (from right)      | R CCW: F→D→B→U
  L CW: U→F→D→B (from left)       | L CCW: B→D→F→U
  F CW: U→R→D→L (from front)      | F CCW: L→D→R→U
  B CW: U→L→D→R (from behind)     | B CCW: R→D→L→U
"""

# ---------------------------------------------------------------------------
# U — clockwise from above (B→R→F→L ring)
# ---------------------------------------------------------------------------
U_CW = [
    (0, 2, 8, 6),
    (1, 5, 7, 3),
    (36, 45, 9, 18),   # ring corner: UBL.L→UBR.B→UFR.R→UFL.F
    (37, 46, 10, 19),  # ring edge:   UL.L→UB.B→UR.R→UF.F
    (38, 47, 11, 20),  # ring corner: UFL.L→UBL.B→UBR.R→UFR.F
]
U_CCW = [
    (6, 8, 2, 0),      # U-face corners: UFL→UFR→UBR→UBL
    (3, 7, 5, 1),      # U-face edges:   UL→UF→UR→UB
    (18, 9, 45, 36),
    (19, 10, 46, 37),
    (20, 11, 47, 38),
]

# ---------------------------------------------------------------------------
# D — clockwise from below (B→L→F→R ring)
# ---------------------------------------------------------------------------
D_CW = [
    (29, 35, 33, 27),  # D-face corners: DFR→DBR→DBL→DFL
    (32, 34, 30, 28),  # D-face edges:   DR→DB→DL→DF
    (15, 51, 42, 24),  # ring corner: DFR.R→DBR.B→DBL.L→DFL.F
    (16, 52, 43, 25),  # ring edge:   DR.R→DB.B→DL.L→DF.F
    (26, 17, 53, 44),  # ring corner: DFR.F→DBR.R→DBL.B→DFL.L
]
D_CCW = [
    (27, 33, 35, 29),
    (28, 30, 34, 32),
    (24, 42, 51, 15),
    (25, 43, 52, 16),
    (44, 53, 17, 26),
]

# ---------------------------------------------------------------------------
# R — clockwise from right (U→B→D→F ring)
# ---------------------------------------------------------------------------
R_CW = [
    (9, 11, 17, 15),   # R-face corners: UFR→UBR→DBR→DFR
    (10, 14, 16, 12),  # R-face edges:   UR→BR→DR→FR
    (8, 45, 35, 26),   # ring corner: UFR.U→UBR.B→DBR.D→DFR.F
    (5, 48, 32, 23),   # ring edge:   UR.U→BR.B→DR.D→FR.F
    (20, 2, 51, 29),   # ring corner: UFR.F→UBR.U→DBR.B→DFR.D
]
R_CCW = [
    (15, 17, 11, 9),
    (12, 16, 14, 10),
    (26, 35, 45, 8),
    (23, 32, 48, 5),
    (29, 51, 2, 20),
]

# ---------------------------------------------------------------------------
# L — clockwise from left (U→F→D→B ring)
# ---------------------------------------------------------------------------
L_CW = [
    (36, 38, 44, 42),  # L-face corners: UBL→UFL→DFL→DBL
    (37, 41, 43, 39),  # L-face edges:   UL→FL→DL→BL
    (0, 18, 27, 53),   # ring corner: UBL.U→UFL.F→DFL.D→DBL.B
    (3, 21, 30, 50),   # ring edge:   UL.U→FL.F→DL.D→BL.B
    (47, 6, 24, 33),   # ring corner: UBL.B→UFL.U→DFL.F→DBL.D
]

L_CCW = [
    (42, 44, 38, 36),
    (39, 43, 41, 37),
    (53, 27, 18, 0),
    (50, 30, 21, 3),
    (33, 24, 6, 47),
]

# ---------------------------------------------------------------------------
# F — clockwise from front (U→R→D→L ring)
# ---------------------------------------------------------------------------
F_CW = [
    (18, 20, 26, 24),  # F-face corners: UFL→UFR→DFR→DFL
    (19, 23, 25, 21),  # F-face edges:   UF→FR→DF→FL
    (6, 9, 29, 44),    # ring corner: UFL.U→UFR.R→DFR.D→DFL.L
    (7, 12, 28, 41),   # ring edge:   UF.U→FR.R→DF.D→FL.L
    (38, 8, 15, 27),   # ring corner: UFL.L→UFR.U→DFR.R→DFL.D
]
F_CCW = [
    (24, 26, 20, 18),
    (21, 25, 23, 19),
    (44, 29, 9, 6),
    (41, 28, 12, 7),
    (27, 15, 8, 38),
]

# ---------------------------------------------------------------------------
# B — clockwise from behind (U→L→D→R ring)
# ---------------------------------------------------------------------------
B_CW = [
    (45, 47, 53, 51),  # B-face corners: UBR→UBL→DBL→DBR (CW in B-view)
    (46, 50, 52, 48),  # B-face edges:   UB→LB→DB→RB
    (0, 42, 35, 11),   # ring corner: UBL.U→DBL.L→DBR.D→UBR.R
    (1, 39, 34, 14),   # ring edge:   UB.U→BL.L→DB.D→BR.R
    (36, 33, 17, 2),   # ring corner: UBL.L→DBL.D→DBR.R→UBR.U
]

B_CCW = [
    (51, 53, 47, 45),
    (48, 52, 50, 46),
    (11, 35, 42, 0),
    (14, 34, 39, 1),
    (2, 17, 33, 36),
]


# ---------------------------------------------------------------------------
# 180° moves: list of 2-tuples (swap pairs)
# Derived from CW cycles: (a,b,c,d) → swap (a,c) and (b,d)
# ---------------------------------------------------------------------------
def _make_180(cw_cycles):
    swaps = []
    for c in cw_cycles:
        a, b, cc, d = c
        swaps.append((a, cc))
        swaps.append((b, d))
    return swaps


U2 = _make_180(U_CW)
D2 = _make_180(D_CW)
R2 = _make_180(R_CW)
L2 = _make_180(L_CW)
F2 = _make_180(F_CW)
B2 = _make_180(B_CW)


# ---------------------------------------------------------------------------
# Unified move dispatch table
# ---------------------------------------------------------------------------
# Values are (cycles, is_180):
#   is_180=False → list of 4-tuples
#   is_180=True  → list of 2-tuples (swaps)
MOVES = {
    'U':  (U_CW,  False),
    "U'": (U_CCW, False),
    'U2': (U2,    True),
    'D':  (D_CW,  False),
    "D'": (D_CCW, False),
    'D2': (D2,    True),
    'R':  (R_CW,  False),
    "R'": (R_CCW, False),
    'R2': (R2,    True),
    'L':  (L_CW,  False),
    "L'": (L_CCW, False),
    'L2': (L2,    True),
    'F':  (F_CW,  False),
    "F'": (F_CCW, False),
    'F2': (F2,    True),
    'B':  (B_CW,  False),
    "B'": (B_CCW, False),
    'B2': (B2,    True),
}
