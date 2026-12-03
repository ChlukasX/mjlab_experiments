"""Download the Pi Plus AMP reference motions into data/motions/ (Mjlab-Piplus-Locomotion-Amp).

Source: bit-bots/pi_mjlab at a pinned commit, directory data/motions/lafan_walk_run_v3_inplace
(7 LAFAN1 walk/run clips retargeted to the Pi Plus, 2 Bit-Bots walk-in-place clips). The LAFAN1
clips have the license CC BY-NC-ND 4.0 (Ubisoft La Forge): non-commercial use only. data/ is not
committed.

The clips are pickle files. Loading a pickle can run code, so the script checks the SHA-256 of
each file before it writes the file.

    uv run python scripts/make_amp_motions.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "b15e3c00ef5d4df79e780cd77e3070ecca21fead"
SOURCE = (
    f"https://raw.githubusercontent.com/bit-bots/pi_mjlab/{COMMIT}"
    "/data/motions/lafan_walk_run_v3_inplace"
)
TARGET = Path("data/motions/piplus_lafan_walk_run_v3_inplace")
CLIPS = {
    "run2_subject1_05.pkl": "8ec74126f8f24797a354640921d1ba697e020c4cec42c9caaac27afa4e84f53a",
    "run2_subject1_06.pkl": "779c93a1de409eb8d22559953747048147081b666291b628e968902493bbeedf",
    "run2_subject1_07.pkl": "bfd6857e8ae6dce259eb36173ffe22c169a13c08890aa7c78fbadc6a39d01f60",
    "walk3_subject2_01.pkl": "afcb4ad2a883c7ecc313ba360730962e6e3c1b5b77b80729576f43d681591af4",
    "walk3_subject2_02.pkl": "d7622d1914c0866aed94adb1a46e1e86554fac7dccc852d34f42cbedcbca5150",
    "walk3_subject2_03.pkl": "dc123166d9fbc90a38f450a5363e4cc3beb8e21ae1167d36e755993f82f6089d",
    "walk3_subject2_04.pkl": "d939ec07ef4553acb45d82110fd7c383a40cbc10f77551f810e48d200281ab0d",
    "walk_in_place_170357.pkl": "5d960a786ee7b2c81702c5390016cff37e7aec7e3e783c03e0f4e3a2440fcfa2",
    "walk_in_place_170450.pkl": "d7c067380226b418e6428c77f567639bb01cd2e7a7f245fd3be595e0f10a5e22",
}


def main() -> int:
    """Download each clip, check its hash, and write it to TARGET."""
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, sha in CLIPS.items():
        path = TARGET / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            print(f"ok   {path}")
            continue
        with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=60) as response:
            data = response.read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            print(f"FAIL {name}: sha256 {got}, expected {sha}", file=sys.stderr)
            return 1
        path.write_bytes(data)
        print(f"new  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
