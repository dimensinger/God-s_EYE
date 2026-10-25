"""Time budget uses original PTS seconds, independently of source frame rate."""
import math
SECONDS_PER_MOVE=5./60.
def depth_from_elapsed(elapsed_seconds, seconds_per_move=SECONDS_PER_MOVE):
    if not math.isfinite(elapsed_seconds) or elapsed_seconds<0:raise ValueError('Elapsed time must be finite and nonnegative')
    if not math.isfinite(seconds_per_move) or seconds_per_move<=0:raise ValueError('Move duration must be finite and positive')
    return 0 if elapsed_seconds==0 else math.floor(elapsed_seconds/seconds_per_move+1e-9)+1
