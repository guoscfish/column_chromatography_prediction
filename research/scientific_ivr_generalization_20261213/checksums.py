"""Print a reproducible SHA-256 manifest. Exclude this manifest, editor and interpreter caches."""
from pathlib import Path
from hashlib import sha256
root=Path(__file__).resolve().parent
for path in sorted(root.rglob('*')):
    name=path.relative_to(root)
    if path.is_file() and name.as_posix()!='SHA256SUMS' and all(not x.startswith('.') and x!='__pycache__' for x in name.parts):
        print(sha256(path.read_bytes()).hexdigest(),name.as_posix(),sep='  ')
