import numpy as np
from scipy.spatial.transform import Rotation as R
import copy

class Cubie:
    def __init__(self, id, initial_pos):
        self.id = id
        self.initial_pos = np.array(initial_pos, dtype=float)
        self.position = np.array(initial_pos, dtype=float)
        self.quaternion = np.array([0., 0., 0., 1.], dtype=float)

    def is_solved(self):
        if np.linalg.norm(self.position - self.initial_pos) > 0.1:
            return False
        q = R.from_quat(self.quaternion)
        vx = q.apply([1, 0, 0])
        vy = q.apply([0, 1, 0])
        vz = q.apply([0, 0, 1])
        if np.linalg.norm(vx - [1, 0, 0]) > 0.1: return False
        if np.linalg.norm(vy - [0, 1, 0]) > 0.1: return False
        if np.linalg.norm(vz - [0, 0, 1]) > 0.1: return False
        return True

class CubeState:
    def __init__(self):
        self.cubies = []
        id_counter = 0
        for x in [-1, 0, 1]:
            for y in [-1, 0, 1]:
                for z in [-1, 0, 1]:
                    self.cubies.append(Cubie(id_counter, [x, y, z]))
                    id_counter += 1

    def apply_move(self, move):
        if not move: return
        face = move[0]
        # WCA notation allows Rw, Lw, etc. Also lowercase r, l etc.
        is_wide = False
        if len(move) > 1 and move[1] == 'w':
            is_wide = True
            modifier = move[2:]
        else:
            modifier = move[1:]
        
        turns = 1
        if modifier.startswith("'"): turns = -1
        elif modifier.startswith("2"): turns = 2

        axis = None
        layers = []
        dir = 1

        if face in ['R', 'r', 'x'] or (face == 'R' and is_wide): axis, dir = 'x', -1
        elif face in ['L', 'l', 'M'] or (face == 'L' and is_wide): axis, dir = 'x', 1
        elif face in ['U', 'u', 'y'] or (face == 'U' and is_wide): axis, dir = 'y', -1
        elif face in ['D', 'd', 'E'] or (face == 'D' and is_wide): axis, dir = 'y', 1
        elif face in ['F', 'f', 'z'] or (face == 'F' and is_wide): axis, dir = 'z', -1
        elif face in ['B', 'b', 'S'] or (face == 'B' and is_wide): axis, dir = 'z', 1
        else: return

        if face == 'R': layers = [1]
        elif face == 'r' or (face == 'R' and is_wide): layers = [1, 0]
        elif face == 'L': layers = [-1]
        elif face == 'l' or (face == 'L' and is_wide): layers = [-1, 0]
        elif face == 'U': layers = [1]
        elif face == 'u' or (face == 'U' and is_wide): layers = [1, 0]
        elif face == 'D': layers = [-1]
        elif face == 'd' or (face == 'D' and is_wide): layers = [-1, 0]
        elif face == 'F': layers = [1]
        elif face == 'f' or (face == 'F' and is_wide): layers = [1, 0]
        elif face == 'B': layers = [-1]
        elif face == 'b' or (face == 'B' and is_wide): layers = [-1, 0]
        elif face == 'M': layers = [0]; dir = 1
        elif face == 'E': layers = [0]; dir = 1
        elif face == 'S': layers = [0]; dir = -1
        elif face == 'x': layers = [-1, 0, 1]; dir = -1
        elif face == 'y': layers = [-1, 0, 1]; dir = -1
        elif face == 'z': layers = [-1, 0, 1]; dir = -1

        axis_vec = [0., 0., 0.]
        if axis == 'x': axis_vec[0] = 1.
        elif axis == 'y': axis_vec[1] = 1.
        elif axis == 'z': axis_vec[2] = 1.

        actual_dir = dir if turns > 0 else -dir
        angle = actual_dir * (np.pi / 2) * abs(turns)

        move_r = R.from_rotvec(np.array(axis_vec) * angle)

        for cubie in self.cubies:
            pos_val = cubie.position[0] if axis == 'x' else cubie.position[1] if axis == 'y' else cubie.position[2]
            if round(pos_val) in layers:
                cubie.position = np.round(move_r.apply(cubie.position))
                curr_r = R.from_quat(cubie.quaternion)
                new_r = move_r * curr_r
                cubie.quaternion = new_r.as_quat()

    def clone(self):
        return copy.deepcopy(self)
