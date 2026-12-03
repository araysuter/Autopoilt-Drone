"""Download the frozen private simulator release and verify every asset."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO = "araysuter/Drone-Recovery96-LeViT256"
REVISION = "d335cac9785fa38a834cd69f41a184b53446d4d9"
PREFIX = "experiments/class-hybrid-dec03/"
ROOT = Path(__file__).resolve().parents[1] / ".flight-demo" / REVISION

def fetch(name):
    return Path(hf_hub_download(REPO, PREFIX + name, revision=REVISION))

if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in json.loads(fetch("assets.json").read_text()).items():
        source = fetch(name)
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Invalid release asset {name}")
        target = ROOT / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source,target)
    with zipfile.ZipFile(ROOT/"runtime.zip") as archive:
        for name in archive.namelist():
            if not name.endswith(".py") or ".." in Path(name).parts or Path(name).is_absolute():
                raise ValueError("Unexpected simulator source in archive")
        archive.extractall(ROOT/"runtime")
    print("Verified class simulator release", REVISION)
