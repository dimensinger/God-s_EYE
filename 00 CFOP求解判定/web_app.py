from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from cfop_solver import analyze_formula
from cfop_solver.notation import FormulaSyntaxError

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
THREE_DIR = ROOT.parent / "APP ui" / "node_modules" / "three"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")
CORS(app)


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/vendor/three/<path:filename>")
def three_vendor(filename: str):
    return send_from_directory(THREE_DIR, filename)


@app.post("/api/analyze")
def analyze():
    payload = request.get_json(silent=True) or {}
    formula = payload.get("formula", "")
    base = payload.get("base", "auto")

    try:
        result = analyze_formula(formula, base=base)
        return jsonify(result)
    except (FormulaSyntaxError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("analysis failed")
        return jsonify({"error": "analysis failed"}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5057, debug=False)
