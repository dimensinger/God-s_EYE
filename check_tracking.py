import json
import numpy as np
data = json.load(open('d:/魔方打乱识别/test_sessions/session_685291b2/observations.json'))

prev_rvec = None
for o in data:
    rvec = o.get('rvec')
    if rvec is not None:
        rvec = np.array(rvec)
        if prev_rvec is not None:
            diff = np.linalg.norm(rvec - prev_rvec)
            if diff > 0.5:
                print(f"JUMP at Frame {o['frame_id']}: diff={diff:.2f}")
        prev_rvec = rvec
print("Done checking jumps.")
