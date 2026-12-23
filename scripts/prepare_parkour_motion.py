"""Install just the two verified Hiking in the Wild reference files for G1 Parkour."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://drive.usercontent.google.com/download?id=10tQylYHdKLVDVnmVHrygLB70neHnPdoF&export=download&confirm=t"
DESTINATION = (
    Path(__file__).resolve().parents[1]
    / "source/humanoid_rl_locomotion/humanoid_rl_locomotion/tasks/vision/unitree/robots/g1_29dof/parkour_motion_reference"
)
FILES = {
    "parkour_motion_without_run.yaml": "f79e5bbc9207976e1610459ab3727a9e1da6d5c0c6cc75793dcec34b81cb7679",
    "parkour_motion_without_run_retargetted.npz": "7cfb7c1dcaa6f2a55a13c4849be9e17b4c960ce4015c500ac0ddfb9d77f4ba5b",
}


def install(archive):
    with ZipFile(archive) as release:
        contents = {}
        for name, digest in FILES.items():
            with release.open("data&model/parkour_motion_reference/" + name) as member:
                contents[name] = member.read(4_000_000)
            if hashlib.sha256(contents[name]).hexdigest() != digest:
                raise ValueError(f"Unexpected content for {name}. Check the upstream release.")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, content in contents.items():
        path = DESTINATION / name
        if path.exists():
            if path.read_bytes() != content:
                raise FileExistsError(f"Refusing to overwrite different motion data at {path}")
        else:
            path.write_bytes(content)
        print("Verified", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded official Data & Model ZIP.")
    args = parser.parse_args()
    if not args.archive and all(
        (DESTINATION / name).is_file() and hashlib.sha256((DESTINATION / name).read_bytes()).hexdigest() == digest
        for name, digest in FILES.items()
    ):
        print("Verified bundled Parkour motion data", DESTINATION)
    elif args.archive:
        install(args.archive)
    else:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "release.zip"
            with urlopen(URL, timeout=60) as response:
                path.write_bytes(response.read(32_000_000))
            install(path)
