# Absolute CFOP backend

This backend analyzes "absolute notation": each face symbol follows the current
position of its color center.

## Color mapping

The mapping follows the current frontend table:

```text
R = red
L = orange
U = white
D = yellow
F = green
B = blue
M = middle slice between L/R
E = middle slice between U/D
S = middle slice between F/B
```

Coordinates are intentionally aligned with the frontend cube model:

```text
x =  1 -> R / red
x = -1 -> L / orange
y =  1 -> U / white
y = -1 -> D / yellow
z =  1 -> F / green
z = -1 -> B / blue
```

## Run the tester

```powershell
cd "D:\魔方打乱识别\00 CFOP求解判定\绝对公式求解后端"
& "D:\魔方打乱识别\.venv\Scripts\python.exe" api.py
```

Then open:

```text
http://127.0.0.1:5057
```

## API

```http
POST /api/analyze
Content-Type: application/json
```

```json
{
  "formula": "R U R' U'",
  "base": "white"
}
```

The response includes `visual_frames`, `visual_turns`, and `selected`, matching
the frontend 3D player contract.
