"""Read-only integrity and code-syntax audit of the isolated continuation."""
import ast,json,hashlib
from .common import ROOT,RUN,dump

def main():
    snapshot=RUN/'p0/source_snapshot';checks=[]
    for old in sorted(snapshot.rglob('*')):
        if not old.is_file(): continue
        relative=old.relative_to(snapshot);current=ROOT/relative
        checks.append(dict(path=str(relative),exists=current.exists(),
            unchanged=current.exists() and current.read_bytes()==old.read_bytes()))
    syntax=[]
    for path in sorted((ROOT/'tools/pose_mixed_joint').glob('*.py')):
        try: ast.parse(path.read_text(encoding='utf-8-sig'));error=None
        except SyntaxError as e: error=str(e)
        syntax.append(dict(path=path.name,error=error))
    result=dict(original_sources_unchanged=all(c['unchanged'] for c in checks),
        original_source_checks=checks,syntax_ok=all(c['error'] is None for c in syntax),syntax=syntax,
        scope='Compared all P0 snapshotted sources, not unrelated files or model weights')
    dump(RUN/'p4/continuation_integrity.json',result)
    print(json.dumps(result),flush=True)
    if not result['original_sources_unchanged'] or not result['syntax_ok']: raise SystemExit(1)
if __name__=='__main__': main()
