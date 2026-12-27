import hashlib
import io
import zipfile

import pytest

from scripts.download_chorales import extract_chorales, extract_music21


def make_archive(chorales, licence=True):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for number in range(chorales):
            z.writestr(f"repo/kern/chor{number:03}.krn", f"chorale {number}")
        z.writestr("repo/Makefile", "not needed")
        if licence:
            z.writestr("repo/LICENSE.txt", "CC BY-NC-SA 4.0")
    return buffer.getvalue()


def test_saves_chorales_with_their_licence(tmp_path):
    folder = tmp_path / "chorales"
    folder.mkdir()
    (folder / "old.krn").write_text("from an earlier download")

    assert extract_chorales(make_archive(370), folder) == 370
    names = {path.name for path in folder.iterdir()}
    assert len(names) == 371
    assert "LICENSE.txt" in names
    assert "old.krn" not in names


@pytest.mark.parametrize("chorales, licence", [(5, True), (370, False)])
def test_bad_download_keeps_existing_files(tmp_path, chorales, licence):
    (tmp_path / "chor001.krn").write_text("good")
    with pytest.raises(ValueError, match="Unexpected download"):
        extract_chorales(make_archive(chorales, licence), tmp_path)
    assert (tmp_path / "chor001.krn").read_text() == "good"


def test_music21_keeps_only_bach_and_checks_the_file(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name in ("bach/bwv1.6.mxl", "bach/notes.txt", "mozart/k80.mxl", "license.txt"):
            z.writestr(f"music21/corpus/{name}", name)
    archive = buffer.getvalue()
    folder = tmp_path / "music21"
    assert extract_music21(archive, folder, hashlib.sha256(archive).hexdigest()) == 1
    assert {path.name for path in folder.iterdir()} == {"bwv1.6.mxl", "license.txt"}
    with pytest.raises(ValueError, match="changed"):
        extract_music21(archive + b"x", folder, hashlib.sha256(archive).hexdigest())
    assert len(list(folder.iterdir())) == 2
