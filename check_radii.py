import json
path = 'd:/魔方打乱识别/God-s_EYE-color-aware-solver/test/color_analysis/mahal_params.json'
data = json.load(open(path))
for cid, st in data.items():
    print(f"Color ID {cid}: radius_90={st['radius_90']:.2f}")
