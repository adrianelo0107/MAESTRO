"""Create a checksummed source archive for a fresh server run. Market data travels separately."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parent


def bundle():
    output=ROOT/"artifacts"
    files=[*sorted((ROOT/"upstream/code").rglob("*.py")),
           *[ROOT/p for p in ("upstream/LICENSE","upstream/NOTICE","experiment.json","train.py","windows.py",
                              "run_queue.py","finalize_scores.py","artifacts/panel.json")]]
    manifest={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (output/"source.json").write_text(json.dumps(manifest,indent=2))
    with tarfile.open(output/"source.tgz","w:gz") as tar:
        for p in [*files,output/"source.json"]:
            tar.add(p,arcname=p.relative_to(ROOT).as_posix())
    print(output/"source.tgz")


if __name__=="__main__":
    bundle()

