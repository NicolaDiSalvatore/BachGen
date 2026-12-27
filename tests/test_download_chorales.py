import io
import zipfile

import pytest

from scripts.download_chorales import extract_chorales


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
