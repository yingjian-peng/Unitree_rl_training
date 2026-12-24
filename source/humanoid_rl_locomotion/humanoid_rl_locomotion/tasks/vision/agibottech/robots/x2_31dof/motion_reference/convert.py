"""Convert the pinned X2 GMR clips to a local, pickle-free NumPy archive."""

import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class _ArrayReader(pickle.Unpickler):
    """Allow only the NumPy array constructors in the source clips (NumPy 1.x and 2.x)."""

    def find_class(self, module, name):
        if (module, name) == ("numpy._core.multiarray", "_reconstruct"):
            return np.core.multiarray._reconstruct
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"Unexpected pickle global {module}.{name}")


def convert(directory: Path):
    manifest = json.loads((HERE / "manifest.json").read_text())
    shapes = {"root_pos": (3,), "root_rot": (4,), "dof_pos": (31,), "key_body_pos": (6, 3)}
    arrays = {key: [] for key in shapes}
    lengths = []
    for clip in manifest["clips"]:
        path = directory / (clip["name"] + ".pkl")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != clip["sha256"]:
            raise ValueError(f"Unexpected source file {path}")
        motion = _ArrayReader(io.BytesIO(raw)).load()
        if motion["fps"] != manifest["fps"] or motion["loop_mode"] != manifest["loop_mode"]:
            raise ValueError(f"Unexpected timing in {path}")
        size = len(motion["root_pos"])
        lengths.append(size)
        for key, shape in shapes.items():
            data = np.asarray(motion[key], dtype=np.float32)
            if data.shape != (size, *shape) or not np.isfinite(data).all():
                raise ValueError(f"Invalid {key} in {path}")
            arrays[key].append(data)
    np.savez_compressed(
        HERE / "motions.npz",
        names=[clip["name"] for clip in manifest["clips"]],
        lengths=lengths,
        **{key: np.concatenate(values) for key, values in arrays.items()},
    )
    print(f"Converted {len(lengths)} X2 motions, {sum(lengths)} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Source walk_and_run directory")
    convert(parser.parse_args().directory)
