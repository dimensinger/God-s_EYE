from __future__ import annotations

import os

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from absolute_cfop import FormulaSyntaxError, analyze_formula

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)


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


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5058")), debug=False)


