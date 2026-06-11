import json
path = 'd:/魔方打乱识别/God-s_EYE-color-aware-solver/test/color_analysis/mahal_params.json'
data = json.load(open(path))
for cid, st in data.items():
    print(f"Color ID {cid}: L={st['center_lab'][0]:.1f}, a={st['center_lab'][1]:.1f}, b={st['center_lab'][2]:.1f}")
