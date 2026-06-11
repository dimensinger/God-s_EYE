import json
data = json.load(open('d:/魔方打乱识别/test_sessions/session_685291b2/observations.json'))
for o in data:
    if o['grade'] == 'A':
        print(f"Frame {o['frame_id']}: keys={list(o.keys())}")
        break
