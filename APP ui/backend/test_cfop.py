import json
from cfop_tracker import CFOPTracker

formula = "R' U' B F' R' D' R' D' F' D F R D R' D2 R D R2 D2 R D' F D F' D2 B' L B L' R2 U' R D2 R' U R D2 R D' R' D2 R D2 R' B R D R' D' R' B' R2 D2"
# Note: the user's formula has some curly quotes like R’ but I will replace them with R' to match Python logic
formula = formula.replace("’", "'")

tracker = CFOPTracker(formula)
result = tracker.analyze()

print("Base Color Detected:", result["base_color"])
print("Total Moves:", len(result["snapshots"]) - 1) # minus Init

c_moves = []
f_moves = []
o_p_moves = []

for snap in result["snapshots"]:
    if snap["phase"] == "Init":
        continue
    if snap["phase"] == "C":
        c_moves.append(snap["move"])
    elif snap["phase"] == "F":
        f_moves.append(snap["move"])
    else:
        o_p_moves.append(snap["move"])

print("\n--- Breakdown ---")
print("C (Cross):", " ".join(c_moves))
print("F (F2L):", " ".join(f_moves))
print("O/P (OLL/PLL):", " ".join(o_p_moves))

# Detailed step-by-step
print("\n--- Detailed ---")
for i, snap in enumerate(result["snapshots"]):
    if snap["phase"] != "Init":
        print(f"Move {i}: {snap['move']} -> Phase: {snap['phase']} | Active Pieces: {snap['activePieceIds']}")
