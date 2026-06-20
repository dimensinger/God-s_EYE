from cube_engine import CubeState

class CFOPTracker:
    def __init__(self, formula):
        # Sanitize formula string to replace typographical quotes with standard ones
        sanitized = formula.replace('’', "'").replace('‘', "'").replace('´', "'").replace('`', "'")
        self.formula_moves = sanitized.strip().split()
        
    def invert_sequence(self, moves):
        inv_moves = []
        for m in reversed(moves):
            if m.endswith("'"): inv_moves.append(m[0])
            elif m.endswith("2"): inv_moves.append(m)
            else: inv_moves.append(m + "'")
        return inv_moves

    def analyze(self):
        # 1. Generate the initial scrambled state
        # Assume the formula SOLVES the cube. 
        # So Initial State = Solved State + Inverted Formula
        solved_state = CubeState()
        initial_state = CubeState()
        
        inv_moves = self.invert_sequence(self.formula_moves)
        for m in inv_moves:
            initial_state.apply_move(m)

        # 2. Simulate forward and detect base color
        # We need to find which face forms a cross first.
        # Centers in our model: 
        # U(y=1, yellow), D(y=-1, white), F(z=1, green), B(z=-1, blue), R(x=1, red), L(x=-1, orange)
        # Let's map faces to their center positions
        centers = {
            "Yellow": (0, 1, 0),
            "White": (0, -1, 0),
            "Green": (0, 0, 1),
            "Blue": (0, 0, -1),
            "Red": (1, 0, 0),
            "Orange": (-1, 0, 0)
        }
        
        # We will track the cube state step by step
        current_state = initial_state.clone()
        snapshots = []
        
        base_color = None
        base_center_pos = None
        
        # Helper to check if a cross is formed for a given center
        def get_cross_edges(state, cx, cy, cz):
            # The 4 edges sharing the face (cx, cy, cz)
            # Find the 4 edges in the solved state
            edges_initial = []
            for c in solved_state.cubies:
                # An edge has 2 non-zero coordinates. 
                # On the given face, the face coordinate must match.
                if c.initial_pos[0]==cx and c.initial_pos[1]==cy and c.initial_pos[2]==cz:
                    continue # center
                if (cx != 0 and c.initial_pos[0] == cx) or \
                   (cy != 0 and c.initial_pos[1] == cy) or \
                   (cz != 0 and c.initial_pos[2] == cz):
                    # Check if it's an edge (abs sum == 2 for edge on a face, since center is 1)
                    if sum(abs(v) for v in c.initial_pos) == 2:
                        edges_initial.append(c)
            
            # Now find these edges in current state and check if they are solved
            unsolved = []
            for edge_init in edges_initial:
                # Find current cubie with this initial_pos
                for c in state.cubies:
                    if (c.initial_pos == edge_init.initial_pos).all():
                        if not c.is_solved():
                            unsolved.append(c.id)
                        break
            return unsolved

        # Helper to find F2L pairs based on base center
        def get_f2l_pairs(state, cx, cy, cz):
            # A pair is a corner and an edge.
            pairs_unsolved = []
            # We find the 4 corners of the base face
            for c in solved_state.cubies:
                if sum(abs(v) for v in c.initial_pos) == 3: # Corner
                    if (cx != 0 and c.initial_pos[0] == cx) or \
                       (cy != 0 and c.initial_pos[1] == cy) or \
                       (cz != 0 and c.initial_pos[2] == cz):
                        # This corner belongs to the base face.
                        # The corresponding F2L edge is directly "above" it relative to the base face.
                        edge_pos = c.initial_pos.copy()
                        if cx != 0: edge_pos[0] = 0
                        if cy != 0: edge_pos[1] = 0
                        if cz != 0: edge_pos[2] = 0
                        
                        # Find these in current state
                        corner_id, edge_id = None, None
                        corner_solved, edge_solved = False, False
                        for curr in state.cubies:
                            if (curr.initial_pos == c.initial_pos).all():
                                corner_id = curr.id
                                corner_solved = curr.is_solved()
                            if (curr.initial_pos == edge_pos).all():
                                edge_id = curr.id
                                edge_solved = curr.is_solved()
                        
                        if not corner_solved or not edge_solved:
                            pairs_unsolved.append([corner_id, edge_id])
            return pairs_unsolved

        # Initial state snapshot
        snapshots.append({
            "move": "Start",
            "phase": "Init",
            "activePieceIds": []
        })

        # Phase State Machine: 0=Detecting Base, 1=Cross, 2=F2L, 3=OLL/PLL, 4=Solved
        current_phase_stage = 0

        for move in self.formula_moves:
            previous_phase_stage = current_phase_stage
            current_state.apply_move(move)
            
            # State 0: Determine base color
            if current_phase_stage == 0:
                for color_name, pos in centers.items():
                    unsolved_cross = get_cross_edges(current_state, *pos)
                    # If we find a cross that has 0 unsolved edges, we transition to F2L immediately!
                    if len(unsolved_cross) == 0:
                        base_color = color_name
                        base_center_pos = pos
                        current_phase_stage = 2
                        break
                    # If it's almost solved (<= 1 unsolved), we lock into Phase C
                    elif len(unsolved_cross) <= 1:
                        base_color = color_name
                        base_center_pos = pos
                        current_phase_stage = 1
                        break
            
            phase = "C"
            active_pieces = []
            flash_pieces = []
            
            if base_color:
                unsolved_cross = get_cross_edges(current_state, *base_center_pos)
                unsolved_f2l = get_f2l_pairs(current_state, *base_center_pos)
                
                # Check for Phase transitions
                if current_phase_stage == 1:
                    # In Phase C: transition to F if cross is fully solved
                    if len(unsolved_cross) == 0:
                        current_phase_stage = 2
                        
                if current_phase_stage == 2:
                    # In Phase F: transition to O/P if all 4 F2L pairs are fully solved
                    if len(unsolved_f2l) == 0:
                        current_phase_stage = 3
                        
                if current_phase_stage == 3:
                    # In Phase O/P: transition to Solved if top layer is completely solved
                    top_cx, top_cy, top_cz = -base_center_pos[0], -base_center_pos[1], -base_center_pos[2]
                    top_unsolved = []
                    for c in current_state.cubies:
                        if (top_cx != 0 and c.initial_pos[0] == top_cx) or \
                           (top_cy != 0 and c.initial_pos[1] == top_cy) or \
                           (top_cz != 0 and c.initial_pos[2] == top_cz):
                            if not c.is_solved():
                                top_unsolved.append(c.id)
                    if len(top_unsolved) == 0:
                        current_phase_stage = 4

                # Handle Flash Events on Transition
                if current_phase_stage > previous_phase_stage:
                    if current_phase_stage == 2: # Completed Cross -> F2L
                        # Flash Cross (Center + 4 edges + 4 side centers)
                        for c in solved_state.cubies:
                            if c.initial_pos[0]==base_center_pos[0] and c.initial_pos[1]==base_center_pos[1] and c.initial_pos[2]==base_center_pos[2]:
                                flash_pieces.append(c.id) # base center
                            elif sum(abs(v) for v in c.initial_pos) == 1:
                                # Add side centers (exclude the top center, base center is already handled but will be skipped here due to if/elif logic if it's hit, wait, sum of abs is 1 for ALL centers)
                                # base center is handled above. Top center is -base_center_pos.
                                if not (c.initial_pos[0]==-base_center_pos[0] and c.initial_pos[1]==-base_center_pos[1] and c.initial_pos[2]==-base_center_pos[2]) and \
                                   not (c.initial_pos[0]==base_center_pos[0] and c.initial_pos[1]==base_center_pos[1] and c.initial_pos[2]==base_center_pos[2]):
                                    flash_pieces.append(c.id)
                            elif sum(abs(v) for v in c.initial_pos) == 2:
                                if (base_center_pos[0] != 0 and c.initial_pos[0] == base_center_pos[0]) or \
                                   (base_center_pos[1] != 0 and c.initial_pos[1] == base_center_pos[1]) or \
                                   (base_center_pos[2] != 0 and c.initial_pos[2] == base_center_pos[2]):
                                    flash_pieces.append(c.id)
                    elif current_phase_stage == 3: # Completed F2L -> O/P
                        # Flash Bottom 2 Layers (All pieces EXCEPT top layer)
                        for c in solved_state.cubies:
                            top_dot = c.initial_pos[0]*(-base_center_pos[0]) + c.initial_pos[1]*(-base_center_pos[1]) + c.initial_pos[2]*(-base_center_pos[2])
                            if top_dot != 1: # If not top layer
                                flash_pieces.append(c.id)
                    elif current_phase_stage == 4: # Completed O/P -> Solved
                        # Flash Everything
                        flash_pieces = [c.id for c in solved_state.cubies]

                # Assign UI labels based on locked Phase
                if current_phase_stage <= 1:
                    phase = "C"
                    active_pieces = unsolved_cross
                elif current_phase_stage == 2:
                    phase = "F"
                    if len(unsolved_f2l) > 0:
                        active_pieces = unsolved_f2l[0]
                elif current_phase_stage == 3:
                    phase = "O/P"
                    # For OLL/PLL highlight
                    top_cx, top_cy, top_cz = -base_center_pos[0], -base_center_pos[1], -base_center_pos[2]
                    top_unsolved = []
                    for c in current_state.cubies:
                        if (top_cx != 0 and c.initial_pos[0] == top_cx) or \
                           (top_cy != 0 and c.initial_pos[1] == top_cy) or \
                           (top_cz != 0 and c.initial_pos[2] == top_cz):
                            if not c.is_solved():
                                top_unsolved.append(c.id)
                    active_pieces = top_unsolved
                elif current_phase_stage == 4:
                    phase = "Solved"
                    active_pieces = []
            
            snapshots.append({
                "move": move,
                "phase": phase,
                "activePieceIds": active_pieces,
                "flashPieces": flash_pieces
            })
            
        return {
            "base_color": base_color,
            "snapshots": snapshots
        }
