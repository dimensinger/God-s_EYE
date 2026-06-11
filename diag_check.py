import json
data = json.load(open('d:/魔方打乱识别/test_sessions/session_685291b2/observations.json'))
grades = [o['grade'] for o in data]
print("Total frames:", len(data))
print("A:", grades.count("A"), "B:", grades.count("B"), "C:", grades.count("C"))

has_rvec = 0
for o in data:
    t1 = o.get("theta1")
    if t1 is not None:
        has_rvec += 1
        print("  Frame %d: grade=%s theta1=%.1f theta2=%.1f reproj=%s" % (
            o["frame_id"], o["grade"], t1, o.get("theta2", 0), o.get("reprojection_error", "N/A")))
print("Frames with rvec:", has_rvec)
