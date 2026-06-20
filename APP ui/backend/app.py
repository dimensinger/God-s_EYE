from flask import Flask, request, jsonify
from flask_cors import CORS
from cfop_tracker import CFOPTracker

app = Flask(__name__)
CORS(app)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.json
    formula = data.get('formula', '')
    
    if not formula:
        return jsonify({"error": "No formula provided"}), 400
        
    try:
        tracker = CFOPTracker(formula)
        result = tracker.analyze()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Run on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
