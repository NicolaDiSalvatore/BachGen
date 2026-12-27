import numpy as np

from scripts.build_dataset import assign_splits, fingerprints, problem, select, similarity, to_record
from src.data.kern import parse_kern


def by_passages(pieces):
    """The same passages with and without rhythm."""
    return {name: (content, content) for name, content in pieces.items()}


def test_select_prefers_the_main_source():
    contents = {"sapp/1": set(range(10)), "sapp/2": set(range(10)), "sapp/3": set(range(5, 15)),
                "music21/a": {0, 1, 2, *range(50, 57)}, "music21/b": set(range(80, 90)), "music21/c": set(range(80, 90))}
    chosen, skipped = select(by_passages(contents), "sapp")
    # Sapp's own versions of a piece stay unless they are the same. Other sources only add missing pieces
    assert chosen == ["sapp/1", "sapp/3", "music21/b"]
    assert set(skipped) == {"sapp/2", "music21/a", "music21/c"}


def test_related_pieces_share_a_split():
    old = {"train/0": set(range(0, 10)), "valid/0": set(range(100, 110)), "test/0": set(range(200, 210))}
    new = {"a": set(range(5, 15)), "b": set(range(105, 115)), "c": set(range(113, 123)), "d": set(range(300, 310)),
           "e": {*range(0, 5), *range(200, 205)}}
    # c is only related to b, and e to both a training and a test piece, which also pulls a along
    assert assign_splits(by_passages(new), by_passages(old)) == {"a": "test", "b": "valid", "c": "valid", "d": "train", "e": "test"}


def test_finds_the_same_music_in_other_note_values_and_keys():
    rng = np.random.default_rng(0)
    piece = np.repeat(rng.integers(48, 80, size=(40, 4)), 2, axis=0)
    slower = np.repeat(piece + 3, 2, axis=0)
    assert similarity(fingerprints(piece), fingerprints(slower)) == 1
    assert similarity(fingerprints(piece), fingerprints(rng.integers(48, 80, size=(80, 4)))) == 0


def make_chorale(notes):
    header = "**kern\t**kern\t**kern\t**kern\n*Ibass\t*Itenor\t*Ialto\t*Isoprn\n*M1/4\t*M1/4\t*M1/4\t*M1/4\n"
    return parse_kern(header + "".join("\t".join([note] * 4) + "\n" for note in notes))


def test_a_few_very_short_notes_are_accepted():
    assert problem(make_chorale(["8.c", "32d", "32e"])) == "many notes shorter than a 16th"  # 2 notes in each of 4 voices
    chorale = make_chorale(["4c"])
    assert problem(chorale) is None
    chorale.voices[0][0].length /= 32
    assert problem(chorale) is None


def test_unmarked_fermatas_are_unknown():
    assert to_record("x", make_chorale(["4c"]))["fermata"] is None
    assert to_record("x", make_chorale(["4c;"]))["fermata"] == [1] * 4
