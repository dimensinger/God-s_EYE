"""Check saved diagnostic values against the previous serializer."""
import json
import tempfile
from pathlib import Path
import backend as B
import numpy as np
from search_storage import write_search_result

cases = [
    dict(colors=np.arange(54, dtype=np.uint8), score=np.float32(.3),
         path=('R', "U'"), trace=[dict(frame=np.int64(211), valid=np.bool_(True))]),
    dict(score=float('inf'), other=np.array([float('nan'), -float('inf')])),
    {(1, 2): np.array([1, 2]), 3: {4, 5}},
]
with tempfile.TemporaryDirectory(dir=B.P/'runtime') as directory:
    for i, value in enumerate(cases):
        file = Path(directory)/f'{i}.json'
        write_search_result(file, value)
        assert json.loads(file.read_text()) == json.loads(json.dumps(B.serializable(value)))
assert np.array_equal([1, 2, 3], np.array([1, 2, 3]))
assert not np.array_equal([1, 2, 3], np.array([1, 2, 4]))
print('Diagnostic storage and replay comparison passed')
