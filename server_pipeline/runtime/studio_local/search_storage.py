"""Save all search diagnostics without indentation or recursive copies."""
import json
import os
from pathlib import Path
from core.pipeline.diagnostics import serializable

def write_search_result(path, result):
    try:
        encoded = json.dumps(result, default=serializable, ensure_ascii=False,
                             allow_nan=False, separators=(',', ':'))
    except (TypeError, ValueError):
        # Preserve the existing representation of exceptional float values and
        # unusual mapping keys instead of emitting non-standard JSON.
        encoded = json.dumps(serializable(result), ensure_ascii=False,
                             separators=(',', ':'))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(encoded, encoding='utf-8')
    os.replace(temporary, path)
