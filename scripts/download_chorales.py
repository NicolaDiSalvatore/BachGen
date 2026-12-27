"""
Download the 370 Bach chorales edited by Craig Stuart Sapp, in Humdrum format.

    python scripts/download_chorales.py

They are licensed CC BY-NC-SA 4.0, unlike BachGen's MIT code: no commercial use, credit the editor,
and share adaptations under the same licence. That's why they are downloaded, not kept in this repository.
"""

import io
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

# A fixed version, so everyone trains on the same files
COMMIT = "5010adee06e7ca977f25d1ab48d61e76e5065d29"
URL = f"https://github.com/craigsapp/bach-370-chorales/archive/{COMMIT}.zip"
CHORALE_COUNT = 370
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "external" / "bach-370-chorales"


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


def main():
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        count = extract_chorales(response.read(), OUTPUT_DIR)
    print(f"Saved {count} chorales to {OUTPUT_DIR}")
    print("Edited by Craig Stuart Sapp, CC BY-NC-SA 4.0: non-commercial use only, see LICENSE.txt")


if __name__ == "__main__":
    main()
