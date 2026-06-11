import sys
import json
from collections import Counter

EXPECTED_STATE = {
    "U": [['W', 'B', 'B'], ['W', 'W', 'W'], ['R', 'G', 'R']],
    "L": [['O', 'O', 'Y'], ['O', 'O', 'B'], ['G', 'G', 'W']],
    "F": [['B', 'O', 'W'], ['W', 'G', 'W'], ['G', 'R', 'R']],
    "R": [['G', 'G', 'W'], ['R', 'R', 'R'], ['Y', 'B', 'B']],
    "B": [['R', 'R', 'B'], ['Y', 'B', 'B'], ['O', 'O', 'O']],
    "D": [['O', 'G', 'G'], ['Y', 'Y', 'Y'], ['Y', 'Y', 'Y']]
}

def check_cube_state(json_path):
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            actual_state = json.load(f)
    except Exception as e:
        print(f"REJECT\nFailed to load JSON file {json_path}. Error: {e}")
        sys.exit(1)

    if "state" in actual_state and "U" not in actual_state:
        actual_state = actual_state["state"]

    all_match = True
    errors = []

    # Count actual colors
    color_counts = Counter()
    for face in ['U', 'L', 'F', 'R', 'B', 'D']:
        if face in actual_state:
            for row in actual_state[face]:
                for color in row:
                    color_counts[str(color).upper()] += 1

    count_errors = []
    for c in ['W', 'Y', 'G', 'B', 'R', 'O']:
        if color_counts[c] != 9:
            count_errors.append(f"Color {c} has {color_counts[c]} pieces (expected 9).")
    
    for c, count in color_counts.items():
        if c not in ['W', 'Y', 'G', 'B', 'R', 'O']:
            count_errors.append(f"Unknown color '{c}' found {count} times.")

    for face in ['U', 'L', 'F', 'R', 'B', 'D']:
        if face not in actual_state:
            errors.append(f"Missing face {face} in JSON.")
            all_match = False
            continue
        
        expected_face = EXPECTED_STATE[face]
        actual_face = actual_state[face]

        for i in range(3):
            for j in range(3):
                try:
                    exp_color = expected_face[i][j].upper()
                    act_color = str(actual_face[i][j]).upper()
                    if exp_color != act_color:
                        errors.append(f"Mismatch on face {face}, piece ({i}, {j}): expected {exp_color}, got {act_color}")
                        all_match = False
                except IndexError:
                    errors.append(f"Missing piece on face {face}, piece ({i}, {j})")
                    all_match = False

    if not all_match or count_errors:
        print("REJECT")
        if count_errors:
            print("Color Count Errors:")
            for err in count_errors:
                print("  - " + err)
            if color_counts.get('O', 0) == 0:
                print("  - explicit alert: missing orange entirely")
        
        if errors:
            print("Piece Mismatches:")
            for err in errors:
                print("  - " + err)
        sys.exit(1)
    else:
        print("PASS")
        sys.exit(0)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_colors.py <path_to_json>")
        sys.exit(1)
    
    check_cube_state(sys.argv[1])
