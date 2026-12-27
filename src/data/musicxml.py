"""Read four-voice chorales in compressed MusicXML (.mxl), with the same strict checks as src.data.kern."""

import io
import zipfile
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree

from src.data.kern import REST, SEMITONES, Chorale, Note

STEPS_PER_QUARTER = 4
VOICE_NAMES = ["sop", "alt", "ten", "bas"]


def find_voices(root) -> list:
    """The soprano, alto, tenor and bass parts. Other parts, such as instruments, are left out."""
    names = {part.get("id"): (part.findtext("part-name") or "").strip().lower() for part in root.iter("score-part")}
    parts = root.findall("part")
    voices = []
    for start in VOICE_NAMES:
        found = [part for part in parts if names.get(part.get("id"), "").startswith(start)]
        if len(found) != 1:
            raise ValueError(f"{len(found)} parts named {start}... among {len(parts)}")
        voices.append(found[0])
    return voices


def read_pitch(note) -> int:
    pitch = note.find("pitch")
    if pitch is None:
        return REST
    alter = Fraction(pitch.findtext("alter") or 0)
    return 12 * (int(pitch.findtext("octave")) + 1) + SEMITONES[pitch.findtext("step").lower()] + int(alter)


def read_part(part) -> tuple[list[Note], list[Fraction], list[tuple[Fraction, Fraction]]]:
    notes, barlines, metres = [], [], []
    now, divisions, tied, skipped = Fraction(0), None, False, False
    for measure in part.findall("measure"):
        where = f"Bar {measure.get('number')}"
        for item in measure:
            if item.tag == "forward":
                skipped = True  # fine after the last note, where it only fills up the bar
            if item.tag == "backup" or (skipped and item.tag == "note"):
                raise ValueError(f"{where}: the voice splits or has a gap")
            if item.tag == "attributes":
                divisions = int(item.findtext("divisions") or divisions or 0)
                if item.find("transpose") is not None:
                    raise ValueError(f"{where}: transposing instrument")
                if (time := item.find("time")) is not None:
                    metres.append((now, Fraction(int(time.findtext("beats")) * 16, int(time.findtext("beat-type")))))
            if item.tag != "note" or item.find("grace") is not None:
                continue
            if item.find("chord") is not None:
                raise ValueError(f"{where}: two notes at once in a voice")
            length = Fraction(int(item.findtext("duration")) * STEPS_PER_QUARTER, divisions)
            pitch, fermata = read_pitch(item), item.find(".//fermata") is not None
            ties = {tie.get("type") for tie in item.findall("tie")}
            if tied and "stop" in ties and notes[-1].pitch == pitch:
                notes[-1].length += length
                notes[-1].fermata |= fermata
            elif tied or "stop" in ties:
                raise ValueError(f"{where}: a tie doesn't continue")
            else:
                notes.append(Note(now, length, pitch, fermata))
            tied = "start" in ties
            now += length
        barlines.append(now)
    if tied:
        raise ValueError("The last note is tied to nothing")
    return notes, barlines, metres


def parse_musicxml(xml: bytes) -> Chorale:
    root = ElementTree.fromstring(xml)
    voices, barlines, metres = zip(*(read_part(part) for part in find_voices(root)))
    if any(other != barlines[0] for other in barlines):
        raise ValueError("The voices don't reach the bar lines together")
    if not metres[0] or any(other != metres[0] for other in metres):
        raise ValueError("No metre, or the voices disagree about it")
    lines = sorted(set(barlines[0]) - {Fraction(0)})
    return Chorale(list(voices), lines, metres[0], lines[-1])


def read_mxl(path: Path) -> Chorale:
    with zipfile.ZipFile(io.BytesIO(Path(path).read_bytes())) as z:
        names = [name for name in z.namelist() if name.endswith((".xml", ".musicxml")) and not name.startswith("META-INF")]
        return parse_musicxml(z.read(names[0]))
