import urllib.request
import json
import sys

formula = "F F R R B L U' L U' D R' D D R D' B' D B D' B D B' D B D' B' F' D D F D F' D' F U' U D' R' D R D' R' D R S' D L D' L' D' B D F' D E' U R D R' D' R' B R R D' R' D' R D R' B' D'"

data = json.dumps({"formula": formula, "base": "auto"}).encode('utf-8')
req = urllib.request.Request("http://127.0.0.1:5057/api/analyze", data=data, headers={'Content-Type': 'application/json'})

try:
    res = urllib.request.urlopen(req)
    print(res.read().decode('utf-8'))
except Exception as e:
    print("Error:", e)
    if hasattr(e, 'read'):
        print(e.read().decode('utf-8'))
    sys.exit(1)
