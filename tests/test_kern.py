import pytest

from src.data.kern import parse_duration, parse_kern, parse_pitch

HEADER = "**kern\t**kern\t**kern\t**kern\n*Ibass\t*Itenor\t*Ialto\t*Isoprn\n*M3/4\t*M3/4\t*M3/4\t*M3/4\n"


@pytest.mark.parametrize("token, pitch", [("4c", 60), ("4C", 48), ("4CC", 36), ("8cc#J", 73), ("4B-", 58), ("4bnX", 71), ("4r", -1)])
def test_pitch(token, pitch):
    assert parse_pitch(token) == pitch


@pytest.mark.parametrize("token, steps", [("4c", 4), ("4.c", 6), ("2..c", 14), ("16c", 1), ("32c", 0.5), ("1c", 16), ("0c", 32)])
def test_duration(token, steps):
    assert parse_duration(token) == steps


def test_reads_voices_ties_repeated_notes_and_bars():
    chorale = parse_kern("!!!SCT: BWV 1\n" + HEADER
                         + "4C\t4G\t4e\t[4g\n=1\t=1\t=1\t=1\n4C\t8G\t2e\t4g]\n.\t8A\t.\t.\n4D\t4B\t.\t4g;\n==\t==\t==\t==\n")
    pitches, starts = chorale.grid()
    assert pitches[0] == [67, 64, 55, 48] and pitches[6] == [67, 64, 57, 48]  # soprano first
    assert [step for step in range(12) if starts[step][0]] == [0, 8]  # the tie joins, the repeated note doesn't
    assert [step for step in range(12) if starts[step][3]] == [0, 4, 8]
    assert chorale.voices[0][1].fermata and not chorale.voices[0][0].fermata
    assert chorale.barlines == [4, 12] and chorale.metres == [(0, 12)] and chorale.length == 12
    assert chorale.info["SCT"] == "BWV 1" and chorale.off_grid() == 0


def test_counts_notes_too_short_for_the_grid():
    chorale = parse_kern(HEADER + "8C\t8G\t8e\t16g\n.\t.\t.\t32a\n.\t.\t.\t32b\n")
    assert chorale.off_grid() == 2
    assert [step[0] for step in chorale.grid()[0]] == [67, 69]


BAR = "=\t=\t=\t=\n"


def beats(count):
    return "4C\t4G\t4e\t4g\n" * count


def test_place_in_bar_after_an_upbeat_and_around_a_repeat():
    # Upbeat, whole bar, a bar cut in two by a repeat sign, whole bar
    chorale = parse_kern(HEADER + BAR.join(beats(n) for n in (1, 3, 2, 1, 3)))
    places, lengths, unexpected = chorale.bars()
    assert places[::4] == [8, 0, 4, 8, 0, 4, 8, 0, 4, 8]
    assert set(lengths) == {12} and unexpected == 0


def test_counts_unexpected_bars():
    assert parse_kern(HEADER + BAR.join(beats(n) for n in (3, 2, 3, 3))).bars()[2] == 1
    assert parse_kern(HEADER + BAR.join(beats(n) for n in (3, 4, 3))).bars()[2] == 1
    assert parse_kern(HEADER + BAR.join(beats(n) for n in (3, 3, 6))).bars()[2] == 1
    assert parse_kern(HEADER + BAR.join(beats(n) for n in (3, 3, 2))).bars()[2] == 0


def test_fermatas_last_as_long_as_the_note():
    chorale = parse_kern(HEADER + beats(1) + "2C\t2G;\t2e\t2g\n")
    assert chorale.fermatas() == [False] * 4 + [True] * 8


def test_skips_rows_where_every_voice_is_held():
    chorale = parse_kern(HEADER + "2C\t2G\t2e\t2g\n.\t.\t.\t.\n4C\t4G\t4e\t4g\n")
    assert chorale.length == 12 and [len(voice) for voice in chorale.voices] == [2, 2, 2, 2]


@pytest.mark.parametrize("music, message", [
    ("4C\t4G\t4e\t2g\n=1\t=1\t=1\t=1\n", "bar line"),
    ("4C\t4G\t4e\t[4g\n4C\t4G\t4e\t4a]\n", "tie"),
    ("4C\t4G\t4e\n", "columns"),
    ("4C\t4G\t4e\t2g\n", "end together"),
])
def test_rejects_broken_music(music, message):
    with pytest.raises(ValueError, match=message):
        parse_kern(HEADER + music)
