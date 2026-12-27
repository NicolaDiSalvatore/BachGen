"""
Download the 370 Bach chorales edited by Craig Stuart Sapp, in Humdrum format, and those that come with music21.

    python scripts/download_chorales.py

Sapp's are licensed CC BY-NC-SA 4.0, unlike BachGen's MIT code: no commercial use, credit the editor,
and share adaptations under the same licence. music21 says some of its music can't be used commercially,
without saying which. That's why they are downloaded, not kept in this repository.
"""

import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

# A fixed version, so everyone trains on the same files
COMMIT = "5010adee06e7ca977f25d1ab48d61e76e5065d29"
URL = f"https://github.com/craigsapp/bach-370-chorales/archive/{COMMIT}.zip"
CHORALE_COUNT = 370
EXTERNAL_DIR = Path(__file__).resolve().parents[1] / "data" / "external"
OUTPUT_DIR = EXTERNAL_DIR / "bach-370-chorales"

MUSIC21_URL = "https://files.pythonhosted.org/packages/f6/3a/8b762bb3172034ee83a9974b35dad632943d30a7ac0d6e27bb31155fefb2/music21-10.5.3-py3-none-any.whl"
MUSIC21_SHA256 = "55463b646957139b92970178276dc9d9658f279ac802dc4a0f48d913c682ffcf"
MUSIC21_DIR = EXTERNAL_DIR / "music21-bach"


def extract_chorales(archive: bytes, output_dir: Path) -> int:
    """Save the chorales and their licence, replacing any earlier download."""
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        files = {PurePosixPath(name).name: name for name in z.namelist()}
        chorales = [name for name in files if name.endswith(".krn")]
        if len(chorales) != CHORALE_COUNT or "LICENSE.txt" not in files:
            raise ValueError(f"Unexpected download: {len(chorales)} chorales instead of {CHORALE_COUNT}, or no licence")

        shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True)
        for name in [*chorales, "LICENSE.txt"]:
            (output_dir / name).write_bytes(z.read(files[name]))
    return len(chorales)


def extract_music21(archive: bytes, output_dir: Path, sha256: str = MUSIC21_SHA256) -> int:
    """Save music21's Bach scores and its note about licences, replacing any earlier download."""
    if hashlib.sha256(archive).hexdigest() != sha256:
        raise ValueError("Unexpected download: the music21 file has changed")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        scores = [name for name in z.namelist() if name.startswith("music21/corpus/bach/") and name.endswith(".mxl")]
        shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True)
        for name in [*scores, "music21/corpus/license.txt"]:
            (output_dir / PurePosixPath(name).name).write_bytes(z.read(name))
    return len(scores)


def download(url: str) -> bytes:
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def main():
    count = extract_chorales(download(URL), OUTPUT_DIR)
    print(f"Saved {count} chorales to {OUTPUT_DIR}")
    print("Edited by Craig Stuart Sapp, CC BY-NC-SA 4.0: non-commercial use only, see LICENSE.txt")
    count = extract_music21(download(MUSIC21_URL), MUSIC21_DIR)
    print(f"Saved {count} music21 scores to {MUSIC21_DIR}: some may not allow commercial use, see license.txt")


if __name__ == "__main__":
    main()
