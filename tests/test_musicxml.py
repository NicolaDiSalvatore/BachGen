import pytest

from src.data.musicxml import parse_musicxml

TIME = "<attributes><divisions>2</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>"


def note(step, octave, duration, extra=""):
    return f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>{duration}</duration>{extra}</note>"


def score(soprano, names=("Soprano", "Alto", "Tenor", "Bass"), others=None):
    """Two bars. The lower voices hold one note in each, unless given."""
    others = others or [note("C", 4, 6), note("C", 4, 6)]
    parts = "".join(f"<score-part id='P{i}'><part-name>{name}</part-name></score-part>" for i, name in enumerate(names))
    music = ""
    for i, name in enumerate(names):
        first, second = soprano if name == "Soprano" else others
        music += f"<part id='P{i}'><measure number='1'>{TIME}{first}</measure><measure number='2'>{second}</measure></part>"
    return f"<score-partwise><part-list>{parts}</part-list>{music}</score-partwise>".encode()


def test_reads_ties_repeated_notes_fermatas_and_bars():
    first = note("G", 4, 4) + note("G", 4, 2, "<tie type='start'/>")
    second = note("G", 4, 2, "<tie type='stop'/>") + note("A", 4, 4, "<notations><fermata/></notations>")
    chorale = parse_musicxml(score((first, second), names=("Bass", "Violin", "Soprano", "Alto", "Tenor")))
    pitches, starts = chorale.grid()
    assert [step[0] for step in pitches[::4]] == [67, 67, 67, 67, 69, 69]
    assert [step for step in range(24) if starts[step][0]] == [0, 8, 16]
    assert chorale.fermatas() == [False] * 16 + [True] * 8
    assert chorale.barlines == [12, 24] and chorale.bars()[0] == list(range(12)) * 2


def test_padding_after_the_last_note_is_ignored():
    padding = "<forward><duration>2</duration></forward>"
    chorale = parse_musicxml(score((note("G", 4, 6), note("G", 4, 4) + padding), others=[note("C", 4, 6), note("C", 4, 4) + padding]))
    assert chorale.length == 20


@pytest.mark.parametrize("second_bar, message", [
    ("<forward><duration>2</duration></forward>" + note("G", 4, 4), "gap"),
    (note("G", 4, 6) + "<backup><duration>6</duration></backup>" + note("E", 4, 6), "splits"),
    (note("G", 4, 6) + note("E", 4, 6, "<chord/>"), "two notes"),
    (note("G", 4, 4), "bar lines"),
    (note("G", 4, 6, "<tie type='stop'/>"), "tie"),
    (note("G", 4, 6, "<tie type='start'/>"), "tied to nothing"),
])
def test_rejects_unclear_music(second_bar, message):
    with pytest.raises(ValueError, match=message):
        parse_musicxml(score((note("G", 4, 6), second_bar)))


def test_needs_four_named_voices():
    with pytest.raises(ValueError, match="sop"):
        parse_musicxml(score((note("G", 4, 6), note("G", 4, 6)), names=("Violin", "Alto", "Tenor", "Bass")))
