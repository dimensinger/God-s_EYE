from __future__ import annotations

import os
import json
import subprocess
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from absolute_cfop import FormulaSyntaxError, analyze_formula

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT / "前端ui"
NODE_SOLVE_SCRIPT = FRONTEND_DIR / "scripts" / "solve_node_cli.js"
VERIFY_FORMULA_SCRIPT = FRONTEND_DIR / "scripts" / "verify_cube_net_formula.js"
CENTER_FIX_SCRIPT = FRONTEND_DIR / "scripts" / "center_fix_cube_net.js"
NATIVE_CFOP_DIR = ROOT / "third_party" / "rubix-cube-solver"
NATIVE_CFOP_EXE = NATIVE_CFOP_DIR / "cfop_api_solver.exe"
MSYS2_UCRT_BIN = Path("C:/msys64/ucrt64/bin")
MSYS2_USR_BIN = Path("C:/msys64/usr/bin")


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/health")
def health():
    return jsonify({"ok": True, "backend": "absolute-cfop"})


@app.post("/api/analyze")
def analyze():
    payload = request.get_json(silent=True) or {}
    formula = str(payload.get("formula", ""))
    base = str(payload.get("base", "auto"))
    try:
        return jsonify(analyze_formula(formula, base))
    except (FormulaSyntaxError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/solve-node")
def solve_node():
    payload = request.get_json(silent=True) or {}
    state_string = str(payload.get("stateString", "")).strip()
    if len(state_string) != 54:
        return jsonify({
            "ok": False,
            "formula": "",
            "source": "invalid-state",
            "candidates": [],
            "diagnostics": {
                "error": f"stateString must be 54 facelets, got {len(state_string)}"
            },
        }), 400

    cube_net_facelet54 = str(payload.get("cubeNetFacelet54", "")).strip()
    requested_base_color = str(payload.get("baseColor", "") or "").strip().lower()
    center_fix = None
    solver_state_string = state_string
    if str(payload.get("stateProtocol", "")).strip() == "cube-net-v1" and cube_net_facelet54:
        center_fix = compute_center_fix_with_cube_net(cube_net_facelet54)
        if center_fix and center_fix.get("ok") and center_fix.get("stateString"):
            solver_state_string = str(center_fix.get("stateString", "")).strip()

    native_diagnostics = None
    native_result = run_native_cfop_solver(solver_state_string, requested_base_color)
    if native_result and native_result.get("ok"):
        combined_formula = combine_formulas(
            str(center_fix.get("formula", "")) if center_fix else "",
            native_result.get("formula", ""),
        )
        if center_fix and center_fix.get("formula"):
            native_result["centerFix"] = center_fix
            native_result["formula"] = combined_formula
            native_result["moveCount"] = move_count(combined_formula)
            native_result["phaseSegments"] = prefix_phase_segments(
                center_fix.get("formula", ""),
                native_result.get("phaseSegments", []),
                str(payload.get("currentPhase", "") or "C"),
            )
            for candidate in native_result.get("candidates", []):
                candidate["formula"] = combined_formula
                candidate["moveCount"] = move_count(combined_formula)
                candidate["centerFix"] = center_fix
                candidate["phaseSegments"] = native_result["phaseSegments"]
        verification = verify_solution_with_cube_net(payload, combined_formula)
        if verification is None or verification.get("solves"):
            if verification:
                native_result["backendVerified"] = True
                native_result["stateAfterSolution"] = verification.get("stateAfterSolution")
                for candidate in native_result.get("candidates", []):
                    candidate["backendVerified"] = True
                    candidate["stateAfterSolution"] = verification.get("stateAfterSolution")
            return jsonify(native_result)
        native_result["backendVerified"] = False
        native_result.setdefault("diagnostics", {})
        native_result["diagnostics"]["verification"] = verification
        native_diagnostics = native_result
    elif native_result:
        native_diagnostics = native_result

    if str(payload.get("stateProtocol", "")).strip() == "cube-net-v1":
        return jsonify({
            "ok": False,
            "formula": "",
            "source": "no-verified-native-cfop",
            "backendVerified": False,
            "candidates": native_diagnostics.get("candidates", []) if native_diagnostics else [],
            "diagnostics": {
                "error": "native CFOP candidate did not pass cube-net-v1 verification",
                "requestedBaseColor": requested_base_color,
                "centerFix": center_fix,
                "nativeCfop": native_diagnostics,
            },
        })

    if not NODE_SOLVE_SCRIPT.exists():
        return jsonify({
            "ok": False,
            "formula": "",
            "source": "adapter-missing",
            "candidates": [],
            "diagnostics": {
                "error": f"Node solve adapter not found: {NODE_SOLVE_SCRIPT}"
            },
        }), 500

    try:
        completed = subprocess.run(
            ["node", str(NODE_SOLVE_SCRIPT)],
            input=jsonify_safe_payload(payload),
            text=True,
            capture_output=True,
            cwd=str(FRONTEND_DIR),
            timeout=12,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return jsonify({
            "ok": False,
            "formula": "",
            "source": "adapter-timeout",
            "candidates": [],
            "diagnostics": {"error": "node solve adapter timed out"},
        }), 504
    except OSError as exc:
        return jsonify({
            "ok": False,
            "formula": "",
            "source": "adapter-launch-error",
            "candidates": [],
            "diagnostics": {"error": str(exc)},
        }), 500

    if completed.returncode != 0:
        return jsonify({
            "ok": False,
            "formula": "",
            "source": "adapter-error",
            "candidates": [],
            "diagnostics": {
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
        }), 500

    try:
        result = json.loads(completed.stdout or "{}")
    except ValueError:
        result = {
            "ok": False,
            "formula": "",
            "source": "adapter-invalid-json",
            "candidates": [],
            "diagnostics": {
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
        }
    if native_diagnostics:
        result.setdefault("diagnostics", {})
        result["diagnostics"]["nativeCfop"] = native_diagnostics
    return jsonify(result)


def run_native_cfop_solver(state_string: str, base_color: str | None = None) -> dict | None:
    if not NATIVE_CFOP_EXE.exists():
        return {
            "ok": False,
            "source": "native-cfop-missing",
            "formula": "",
            "candidates": [],
            "diagnostics": {
                "error": f"native CFOP solver is not built: {NATIVE_CFOP_EXE}",
                "build": f"Run {NATIVE_CFOP_DIR / 'build_cfop_api.ps1'} after installing a C++17 compiler",
            },
        }
    try:
        command = [str(NATIVE_CFOP_EXE), state_string]
        if base_color:
            command.append(base_color)
        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
            cwd=str(NATIVE_CFOP_DIR),
            env=native_solver_env(),
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "source": "native-cfop-timeout",
            "formula": "",
            "candidates": [],
            "diagnostics": {"error": "native CFOP solver timed out"},
        }
    except OSError as exc:
        return {
            "ok": False,
            "source": "native-cfop-launch-error",
            "formula": "",
            "candidates": [],
            "diagnostics": {"error": str(exc)},
        }

    if completed.returncode != 0:
        return {
            "ok": False,
            "source": "native-cfop-error",
            "formula": "",
            "candidates": [],
            "diagnostics": {
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "returncode": completed.returncode,
            },
        }

    try:
        return json.loads(completed.stdout or "{}")
    except ValueError:
        return {
            "ok": False,
            "source": "native-cfop-invalid-json",
            "formula": "",
            "candidates": [],
            "diagnostics": {
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            },
        }


def verify_solution_with_cube_net(payload: dict, formula: str) -> dict | None:
    cube_net_facelet54 = str(payload.get("cubeNetFacelet54", "")).strip()
    if not cube_net_facelet54:
        return None
    if not VERIFY_FORMULA_SCRIPT.exists():
        return {
            "ok": False,
            "solves": False,
            "error": f"formula verifier not found: {VERIFY_FORMULA_SCRIPT}",
        }
    try:
        completed = subprocess.run(
            ["node", str(VERIFY_FORMULA_SCRIPT)],
            input=json.dumps({
                "cubeNetFacelet54": cube_net_facelet54,
                "formula": formula or "",
            }, ensure_ascii=False),
            text=True,
            capture_output=True,
            cwd=str(FRONTEND_DIR),
            timeout=5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "solves": False, "error": "formula verification timed out"}
    except OSError as exc:
        return {"ok": False, "solves": False, "error": str(exc)}

    try:
        result = json.loads(completed.stdout or "{}")
    except ValueError:
        result = {
            "ok": False,
            "solves": False,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    if completed.returncode != 0:
        result.setdefault("stderr", completed.stderr)
    return result


def compute_center_fix_with_cube_net(cube_net_facelet54: str) -> dict | None:
    if not cube_net_facelet54 or not CENTER_FIX_SCRIPT.exists():
        return None
    try:
        completed = subprocess.run(
            ["node", str(CENTER_FIX_SCRIPT)],
            input=json.dumps({"cubeNetFacelet54": cube_net_facelet54}, ensure_ascii=False),
            text=True,
            capture_output=True,
            cwd=str(FRONTEND_DIR),
            timeout=5,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"ok": False, "formula": "", "error": str(exc)}

    try:
        result = json.loads(completed.stdout or "{}")
    except ValueError:
        result = {
            "ok": False,
            "formula": "",
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    if completed.returncode != 0:
        result.setdefault("stderr", completed.stderr)
    return result


def combine_formulas(*formulas: str) -> str:
    return " ".join(
        token
        for formula in formulas
        for token in str(formula or "").strip().split()
        if token
    )


def move_count(formula: str) -> int:
    return len(str(formula or "").strip().split())


def prefix_phase_segments(prefix_formula: str, phase_segments: list, phase: str) -> list:
    prefix_moves = str(prefix_formula or "").strip().split()
    if not prefix_moves:
        return phase_segments

    offset = len(prefix_moves)
    prefixed = [{
        "phase": phase if phase and phase != "Solved" else "P",
        "start": 0,
        "end": offset - 1,
        "moveCount": offset,
        "moves": prefix_moves,
        "formula": " ".join(prefix_moves),
    }]

    for segment in phase_segments or []:
        next_segment = dict(segment)
        if isinstance(next_segment.get("start"), int):
            next_segment["start"] += offset
        if isinstance(next_segment.get("end"), int):
            next_segment["end"] += offset
        prefixed.append(next_segment)
    return prefixed


def native_solver_env() -> dict[str, str]:
    env = os.environ.copy()
    runtime_paths = [
        str(path)
        for path in (MSYS2_UCRT_BIN, MSYS2_USR_BIN)
        if path.exists()
    ]
    if runtime_paths:
        env["PATH"] = os.pathsep.join([*runtime_paths, env.get("PATH", "")])
    return env


def jsonify_safe_payload(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


if __name__ == "__main__":
    app.run(
        host=os.environ.get("SOLVER_HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "5058")),
        debug=False,
    )
