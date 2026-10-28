"""
CubeStateEngine — core state machine for a 3×3 Rubik's cube.

Part I implementation per 技术文档2.0.md §2.1 (Morphology) and §2.2 (Bitboard).
"""

from __future__ import annotations
from core.temporal.engine.move_tables import MOVES

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
W, Y, G, B, R, O = 0, 1, 2, 3, 4, 5   # White(U) Yellow(D) Green(F) Blue(B) Red(R) Orange(L)
UNKNOWN = 7                              # 0b111 — occluded/unknown facelet

# Axis indices (index into self.thetas)
U_AX, D_AX, L_AX, R_AX, F_AX, B_AX = 0, 1, 2, 3, 4, 5

# Epsilon for float-zero check on theta values
EPSILON = 1e-4

# Valid parallel axis pairs (simultaneous rotation is only physically possible for parallel faces)
_PARALLEL_PAIRS: frozenset[frozenset[int]] = frozenset({
    frozenset({U_AX, D_AX}),
    frozenset({L_AX, R_AX}),
    frozenset({F_AX, B_AX}),
})

# Center facelet indices (these never move under any legal move)
CENTER_INDICES = (4, 13, 22, 31, 40, 49)

# Solved-state color for each center: maps center index → color
_SOLVED_CENTER_COLOR = {4: W, 13: R, 22: G, 31: Y, 40: O, 49: B}

# Full solved state: 9 facelets per face, all same color as center
_SOLVED_COLORS = (
    [W] * 9 +   # U face: indices 0-8
    [R] * 9 +   # R face: indices 9-17
    [G] * 9 +   # F face: indices 18-26
    [Y] * 9 +   # D face: indices 27-35
    [O] * 9 +   # L face: indices 36-44
    [B] * 9     # B face: indices 45-53
)


# ---------------------------------------------------------------------------
# CubeStateEngine
# ---------------------------------------------------------------------------
class CubeStateEngine:
    """
    Stores the full state of a 3×3 Rubik's cube as three 64-bit integers (bitboard)
    plus six rotation-axis angles (morphology DOF).

    Bitboard layout:
      state_1: facelets 0–20  (63 bits used, 3 bits per facelet)
      state_2: facelets 21–41 (63 bits used)
      state_3: facelets 42–53 (36 bits used)

    Color encoding (3 bits): W=0, Y=1, G=2, B=3, R=4, O=5, UNKNOWN=7
    """

    __slots__ = ('state_1', 'state_2', 'state_3', 'thetas')

    def __init__(self) -> None:
        self.state_1: int = 0
        self.state_2: int = 0
        self.state_3: int = 0
        self.thetas: list[float] = [0.0] * 6  # indexed by *_AX constants

    # ------------------------------------------------------------------
    # Class-level factories
    # ------------------------------------------------------------------
    @classmethod
    def solved(cls) -> 'CubeStateEngine':
        """Return a cube in the solved (home) state."""
        engine = cls()
        for idx, color in enumerate(_SOLVED_COLORS):
            engine.set_facelet(idx, color)
        return engine

    @classmethod
    def from_json(cls, payload: dict) -> 'CubeStateEngine':
        """
        Construct from the Vision→Engine JSON contract (技术文档2.0 §4.1).

        Expected keys:
          pose:        {rotation_vector, translation_vector}  (ignored here, stored if needed)
          morphology:  {active_axes: [str, ...], angles: [float, ...]}
          color_state: {state_1: int, state_2: int, state_3: int}
        """
        engine = cls()

        cs = payload.get('color_state', {})
        engine.state_1 = int(cs.get('state_1', 0))
        engine.state_2 = int(cs.get('state_2', 0))
        engine.state_3 = int(cs.get('state_3', 0))

        morph = payload.get('morphology', {})
        axis_name_map = {'U': U_AX, 'D': D_AX, 'L': L_AX, 'R': R_AX, 'F': F_AX, 'B': B_AX}
        axes = morph.get('active_axes', [])
        angles = morph.get('angles', [])
        if axes and angles:
            ax_ids = [axis_name_map[a] for a in axes]
            engine.update_morphology(ax_ids, angles)

        return engine

    # ------------------------------------------------------------------
    # Bitboard: low-level read/write
    # ------------------------------------------------------------------
    def _register_and_shift(self, index: int) -> tuple[str, int]:
        """Map a facelet index (0–53) to (register_name, bit_shift)."""
        if index <= 20:
            return 'state_1', index * 3
        elif index <= 41:
            return 'state_2', (index - 21) * 3
        else:
            return 'state_3', (index - 42) * 3

    def get_facelet(self, index: int) -> int:
        """Read the 3-bit color of a single facelet (0–53). Returns 0–7."""
        reg, shift = self._register_and_shift(index)
        return (getattr(self, reg) >> shift) & 0b111

    def set_facelet(self, index: int, color: int) -> None:
        """Write the 3-bit color of a single facelet (0–53). color must be 0–7."""
        reg, shift = self._register_and_shift(index)
        bits = color & 0b111
        old = getattr(self, reg)
        new = (old & ~(0b111 << shift)) | (bits << shift)
        setattr(self, reg, new)

    def get_all_facelets(self) -> list[int]:
        """Return all 54 facelet colors as a list (index 0 first)."""
        return [self.get_facelet(i) for i in range(54)]

    # ------------------------------------------------------------------
    # Morphology: rotation-axis DOF + parallel-axis constraint
    # ------------------------------------------------------------------
    def update_morphology(self, active_axes: list[int], angles: list[float]) -> None:
        """
        Update the rotation angles for a set of axes.

        active_axes: list of axis IDs (use *_AX constants)
        angles:      corresponding angles in degrees

        Raises ValueError if the physics constraints are violated:
          - More than 2 axes non-zero simultaneously
          - Two non-zero axes that are not a parallel pair
        """
        if len(active_axes) != len(angles):
            raise ValueError("active_axes and angles must have the same length")

        non_zero = [ax for ax, theta in zip(active_axes, angles) if abs(theta) > EPSILON]

        if len(non_zero) > 2:
            raise ValueError(
                f"Lock-up: {len(non_zero)} axes non-zero simultaneously (max 2)"
            )

        if len(non_zero) == 2:
            pair = frozenset(non_zero)
            if pair not in _PARALLEL_PAIRS:
                names = {U_AX: 'U', D_AX: 'D', L_AX: 'L', R_AX: 'R', F_AX: 'F', B_AX: 'B'}
                raise ValueError(
                    f"Lock-up: axes {names[non_zero[0]]} and {names[non_zero[1]]} "
                    f"are adjacent (not parallel) — cannot rotate simultaneously"
                )

        for ax, theta in zip(active_axes, angles):
            self.thetas[ax] = theta

    # ------------------------------------------------------------------
    # Move application
    # ------------------------------------------------------------------
    def apply_move(self, move: str) -> None:
        """
        Apply a named move: U, U', U2, D, D', D2, R, R', R2, L, L', L2, F, F', F2, B, B', B2.

        Uses precomputed cycle tables from move_tables.py.
        All facelets in a cycle are read first, then written — no read-after-write hazard.
        """
        cycles, is_180 = MOVES[move]

        if is_180:
            # 2-cycles: swap pairs
            for a, b in cycles:
                va, vb = self.get_facelet(a), self.get_facelet(b)
                self.set_facelet(a, vb)
                self.set_facelet(b, va)
        else:
            # 4-cycles: (a,b,c,d) → new[b]=old[a], new[c]=old[b], new[d]=old[c], new[a]=old[d]
            for a, b, c, d in cycles:
                va = self.get_facelet(a)
                vb = self.get_facelet(b)
                vc = self.get_facelet(c)
                vd = self.get_facelet(d)
                self.set_facelet(b, va)
                self.set_facelet(c, vb)
                self.set_facelet(d, vc)
                self.set_facelet(a, vd)

    def apply_sequence(self, moves: list[str]) -> None:
        """Apply a sequence of named moves."""
        for m in moves:
            self.apply_move(m)

    # ------------------------------------------------------------------
    # Output interface
    # ------------------------------------------------------------------
    def get_render_state(self) -> dict:
        """
        Return the rendering payload for the frontend (技术文档2.0 §4.2).

        {
          "state_1": int,    # uint64 bitboard for facelets 0-20
          "state_2": int,    # uint64 bitboard for facelets 21-41
          "state_3": int,    # uint64 bitboard for facelets 42-53
          "thetas":  [float] # 6 rotation angles [U,D,L,R,F,B]
        }
        """
        return {
            'state_1': self.state_1,
            'state_2': self.state_2,
            'state_3': self.state_3,
            'thetas': list(self.thetas),
        }

    # ------------------------------------------------------------------
    # Geometry: Keypoint calculation for Vision Pipeline
    # ------------------------------------------------------------------
    @staticmethod
    def calculate_keypoints(
        axis: str,
        theta1: float,
        theta2: float,
        output_file: str | None = None
    ) -> dict:
        """
        计算魔方14个关键点的3D坐标（6个中心点 + 8个顶点）。

        坐标系定义（与用户文档一致）：
        - 原点：魔方几何中心
        - X轴正方向：绿色中心 (G)
        - Y轴正方向：红色中心 (R)
        - Z轴正方向：白色中心 (W)
        - 半边长 = 1.5

        参数:
            axis: 旋转轴，'x'（绿/蓝）、'y'（红/橙）或 'z'（白/黄）
            theta1: 正方向面旋转角（度，顺时针为正），范围 [-180, 180]
                  'x'轴时为绿色面，'y'轴时为红色面，'z'轴时为白色面
            theta2: 负方向面旋转角（度，顺时针为正），范围 [-180, 180]
                  'x'轴时为蓝色面，'y'轴时为橙色面，'z'轴时为黄色面
            output_file: 如果提供，将结果写入该文件

        返回:
            dict: {
                'centers': {name: (x, y, z), ...},  # 6个中心点
                'vertices': {name: (x, y, z), ...}  # 8个顶点
            }
        """
        import math

        if axis not in ('x', 'y', 'z'):
            raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis}")

        HALF = 1.5  # 半边长

        # 6个中心点（固定不变）
        centers = {
            'G': (HALF, 0.0, 0.0),   # 绿中心，+X
            'B': (-HALF, 0.0, 0.0),  # 蓝中心，-X
            'R': (0.0, HALF, 0.0),   # 红中心，+Y
            'O': (0.0, -HALF, 0.0),  # 橙中心，-Y
            'W': (0.0, 0.0, HALF),   # 白中心，+Z
            'Y': (0.0, 0.0, -HALF),  # 黄中心，-Z
        }

        # 转换角度为弧度
        # 根据右手定则：拇指指向轴正方向，四指弯曲为旋转正方向（逆时针）
        # 正方向面(UFR=白绿红)：从轴正方向看，顺时针 = 逆时针负方向 = -theta
        # 负方向面(BLD=蓝橙黄)：从轴负方向看，顺时针 = 逆时针负方向 = -theta（但轴反向）
        # 实际上对于BLD面，从轴负方向看顺时针 = 标准旋转矩阵的-theta
        t1_rad = math.radians(theta1)   # 正方向面
        t2_rad = math.radians(theta2)   # 负方向面

        # 预计算两个旋转角的三角函数值
        # 所有轴：theta1 用 -theta，theta2 用 +theta
        cos_t1_neg, sin_t1_neg = math.cos(-t1_rad), math.sin(-t1_rad)
        cos_t2_pos, sin_t2_pos = math.cos(t2_rad), math.sin(t2_rad)

        # 8个顶点的命名：<X向颜色>_<Y向颜色>_<Z向颜色>
        vertices = {}

        if axis == 'x':
            # X轴旋转：绿面(+X)用theta1，蓝面(-X)用theta2，影响Y和Z坐标
            # 根据顶点名称的第一个字符判断属于哪个面
            rot_map = {'G': (cos_t1_neg, sin_t1_neg), 'B': (cos_t2_pos, sin_t2_pos)}
            for sx, x_col in [(1, 'G'), (-1, 'B')]:
                x = sx * HALF
                cos_t, sin_t = rot_map[x_col]
                for sy, y_col in [(1, 'R'), (-1, 'O')]:
                    for sz, z_col in [(1, 'W'), (-1, 'Y')]:
                        y_raw = sy * HALF
                        z_raw = sz * HALF
                        # 绕X轴旋转：Y' = Y*cos - Z*sin, Z' = Y*sin + Z*cos
                        y = y_raw * cos_t - z_raw * sin_t
                        z = y_raw * sin_t + z_raw * cos_t
                        name = f"{x_col}_{y_col}_{z_col}"
                        vertices[name] = (x, y, z)

        elif axis == 'y':
            # Y轴旋转：红面(+Y)用theta1，橙面(-Y)用theta2，影响X和Z坐标
            rot_map = {'R': (cos_t1_neg, sin_t1_neg), 'O': (cos_t2_pos, sin_t2_pos)}
            for sy, y_col in [(1, 'R'), (-1, 'O')]:
                y = sy * HALF
                cos_t, sin_t = rot_map[y_col]
                for sx, x_col in [(1, 'G'), (-1, 'B')]:
                    for sz, z_col in [(1, 'W'), (-1, 'Y')]:
                        x_raw = sx * HALF
                        z_raw = sz * HALF
                        # 绕Y轴旋转：X' = X*cos + Z*sin, Z' = -X*sin + Z*cos
                        x = x_raw * cos_t + z_raw * sin_t
                        z = -x_raw * sin_t + z_raw * cos_t
                        name = f"{x_col}_{y_col}_{z_col}"
                        vertices[name] = (x, y, z)

        else:  # axis == 'z'
            # Z轴旋转：白面(+Z)用theta1，黄面(-Z)用theta2，影响X和Y坐标
            rot_map = {'W': (cos_t1_neg, sin_t1_neg), 'Y': (cos_t2_pos, sin_t2_pos)}
            for sz, z_col in [(1, 'W'), (-1, 'Y')]:
                z = sz * HALF
                cos_t, sin_t = rot_map[z_col]
                for sx, x_col in [(1, 'G'), (-1, 'B')]:
                    for sy, y_col in [(1, 'R'), (-1, 'O')]:
                        x_raw = sx * HALF
                        y_raw = sy * HALF
                        # 绕Z轴旋转：X' = X*cos - Y*sin, Y' = X*sin + Y*cos
                        x = x_raw * cos_t - y_raw * sin_t
                        y = x_raw * sin_t + y_raw * cos_t
                        name = f"{x_col}_{y_col}_{z_col}"
                        vertices[name] = (x, y, z)

        result = {
            'centers': centers,
            'vertices': vertices
        }

        # 写入文件（如果指定）
        if output_file:
            lines = []
            lines.append(f"旋转轴: {axis}")
            lines.append(f"旋转角度: {theta1}度, {theta2}度")
            lines.append("")
            lines.append("六个中心点坐标:")
            color_names = {'G': '绿', 'B': '蓝', 'R': '红', 'O': '橙', 'W': '白', 'Y': '黄'}
            for code, name in color_names.items():
                x, y, z = centers[code]
                lines.append(f"  {name} ({code}): ({x:.3f}, {y:.3f}, {z:.3f})")

            lines.append("")
            lines.append("八个顶点坐标:")
            for name, (x, y, z) in sorted(vertices.items()):
                lines.append(f"  {name}: ({x:.3f}, {y:.3f}, {z:.3f})")

            with open(output_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines))

        return result

    # ------------------------------------------------------------------
    # Validation helpers (used in tests)
    # ------------------------------------------------------------------
    def centers_ok(self) -> bool:
        """Return True if all 6 center facelets match the solved-state colors."""
        return all(
            self.get_facelet(idx) == color
            for idx, color in _SOLVED_CENTER_COLOR.items()
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CubeStateEngine):
            return NotImplemented
        return (
            self.state_1 == other.state_1
            and self.state_2 == other.state_2
            and self.state_3 == other.state_3
        )

    def __repr__(self) -> str:
        return (
            f"CubeStateEngine(s1={self.state_1:#x}, "
            f"s2={self.state_2:#x}, s3={self.state_3:#x})"
        )
