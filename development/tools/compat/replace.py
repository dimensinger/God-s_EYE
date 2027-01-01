"""Replace an optional offline decoder. All other resources are preserved."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("original", type=Path)
parser.add_argument("decoder", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
name = args.decoder.name
if name not in ("hevc.wasm", "ffv1.wasm"):
    parser.error("Select an offline decoder by its original filename")
page = args.original.read_bytes()
marker = b'<script id="assets" type="application/json">'
if page.count(marker) != 1:
    parser.error("Expected one GodsEye resource block")
before, _, tail = page.partition(marker)
resources, end, rest = tail.partition(b"</script>")
bundle = json.loads(resources)
if not end or name not in bundle["files"]:
    parser.error("The supplied edition does not contain this decoder")
wasm = args.decoder.read_bytes()
if not wasm.startswith(b"\x00asm\x01\x00\x00\x00"):
    parser.error("Not a WebAssembly module")
bundle["files"][name] = {
    "size": len(wasm),
    "sha256": hashlib.sha256(wasm).hexdigest(),
    "data": base64.b64encode(gzip.compress(wasm, mtime=0)).decode("ascii"),
}
data = json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
with args.destination.open("xb") as stream:
    stream.write(before + marker + data.encode("utf-8") + end + rest)
print(bundle["files"][name]["sha256"])
