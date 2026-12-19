"""Fetch only the three pinned upstream files needed by this simulation."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "assets"
GITHUB = "https://raw.githubusercontent.com/"
PLANT = (
    GITHUB
    + "Andrew-Luo1/mujoco_playground_new/179d98010a8320b42048be53bddac6b678e842b8/mujoco_playground/_src/locomotion/go1/xmls/"
)
POLICY = (
    GITHUB
    + "yardenas/safe-learning/35864fcff8b6261b8d8305b93de4f25f8cd25302/docs/policies/SPiDR/"
)
FILES = {
    "robot.xml": (
        PLANT + "go1_mjx_feetonly.xml",
        "c33da7ff33b33d305163b6b05fadde9430b8777ccf1db88fda2e58d9cfabf82a",
    ),
    "scene.xml": (
        PLANT + "scene_mjx_feetonly_flat_terrain.xml",
        "50f2ea699414c96fb93e06ef11c7b044466494ae66095eeef8a03094b16474f7",
    ),
    "spidr.onnx": (
        POLICY + "sac_2j3klu63.onnx",
        "9b2f752c0d0fb376b3c4f91b9a9954b4eac415495498323ac73897d6e10918d9",
    ),
}


def check(name, data):
    if hashlib.sha256(data).hexdigest() != FILES[name][1]:
        raise ValueError(f"Unexpected content in {name}. Check the upstream revision.")
    return data


def load(name):
    return check(name, (ROOT / name).read_bytes())


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for name, (url, _) in FILES.items():
        if not (ROOT / name).exists():
            with urlopen(url, timeout=35) as response:
                data = check(name, response.read())
            (ROOT / name).write_bytes(data)
        load(name)
        print("Verified", name)
