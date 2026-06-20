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

    native_diagnostics = None
    native_result = run_native_cfop_solver(state_string)
    if native_result and native_result.get("ok") and native_result.get("formula"):
        return jsonify(native_result)
    if native_result:
        native_diagnostics = native_result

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


def run_native_cfop_solver(state_string: str) -> dict | None:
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
        completed = subprocess.run(
            [str(NATIVE_CFOP_EXE), state_string],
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
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5058")), debug=False)
