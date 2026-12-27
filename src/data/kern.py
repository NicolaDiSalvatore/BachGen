"""Read four-voice chorales in Humdrum **kern format, keeping what pitches alone lose: repeated notes, bars and fermatas."""

import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

VOICES = ["soprn", "alto", "tenor", "bass"]
STEPS_PER_WHOLE = 16
REST = -1
SEMITONES = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
DURATION = re.compile(r"(\d+)(\.*)")
PITCH = re.compile(r"([a-g]+|[A-G]+)(#+|-+)?")


@dataclass
class Note:
    start: Fraction  # in 16th notes, like everything below
    length: Fraction
    pitch: int  # MIDI, or REST
    fermata: bool = False


@dataclass
class Chorale:
    voices: list[list[Note]]  # soprano, alto, tenor, bass
    barlines: list[Fraction]
    metres: list[tuple[Fraction, Fraction]]  # when each one starts, and the length of its bars
    length: Fraction
    info: dict[str, str] = field(default_factory=dict)

    def off_grid(self) -> int:
        """Notes that don't start and end exactly on a 16th note."""
        return sum(note.start.denominator > 1 or note.length.denominator > 1 for voice in self.voices for note in voice)

    def grid(self) -> tuple[list[list[int]], list[list[bool]]]:
        """Pitch of each voice at each 16th note, and whether a note starts there."""
        steps = int(self.length)
        pitches = [[REST] * 4 for _ in range(steps)]
        starts = [[False] * 4 for _ in range(steps)]
        for voice, notes in enumerate(self.voices):
            for note in notes:
                first = -(-note.start // 1)
                for step in range(first, min(steps, -(-(note.start + note.length) // 1))):
                    pitches[step][voice] = note.pitch
                    starts[step][voice] = step == first and note.pitch != REST
        return pitches, starts

    def fermatas(self) -> list[bool]:
        """Whether any voice holds a note with a fermata at each 16th note: that's where phrases end."""
        steps = [False] * int(self.length)
        for note in (note for voice in self.voices for note in voice if note.fermata):
            for step in range(-(-note.start // 1), min(len(steps), -(-(note.start + note.length) // 1))):
                steps[step] = True
        return steps

    def bars(self) -> tuple[list[int], list[int], int]:
        """Place in the bar and length of the bar at each 16th note, and how many bars have an unexpected length."""
        edges = sorted({Fraction(0), *self.barlines, self.length})
        places, lengths, unexpected = [], [], 0
        cut = Fraction(0)  # how much of a bar came before the repeat sign that cuts it
        for index, (start, end) in enumerate(zip(edges, edges[1:])):
            metre = [length for time, length in self.metres if time <= start][-1]
            size, first = end - start, Fraction(0)
            if size < metre and index == 0:
                first = metre - size  # upbeat
            elif cut and cut + size == metre:
                first = cut
            elif size > metre:
                unexpected += 1
            elif size < metre and index < len(edges) - 2:  # the last bar may be short
                unexpected += size + edges[index + 2] - end != metre
            cut = size if size < metre and not first else Fraction(0)
            places += [int(first) + step for step in range(int(size))]
            lengths += [int(metre)] * int(size)
        return places, lengths, unexpected


def parse_duration(token: str) -> Fraction:
    match = DURATION.search(token)
    if not match:
        raise ValueError(f"No duration in {token!r}")
    digits, dots = match.groups()
    # 0 is a breve: two whole notes
    whole = Fraction(2) if digits == "0" else Fraction(1, int(digits))
    return whole * STEPS_PER_WHOLE * (2 - Fraction(1, 2 ** len(dots)))


def parse_pitch(token: str) -> int:
    if "r" in token:
        return REST
    match = PITCH.search(token)
    if not match:
        raise ValueError(f"No pitch in {token!r}")
    letters, accidental = match.group(1), match.group(2) or ""
    octave = 4 + len(letters) if letters.islower() else 5 - len(letters)
    return 12 * octave + SEMITONES[letters[0].lower()] + accidental.count("#") - accidental.count("-")


def parse_kern(text: str) -> Chorale:
    info, barlines, metres = {}, [], []
    voices, tied, ends = [[] for _ in range(4)], [False] * 4, [Fraction(0)] * 4
    columns, now = None, Fraction(0)

    for number, line in enumerate(text.splitlines(), start=1):
        if line.startswith("!!!"):
            key, _, value = line[3:].partition(":")
            info.setdefault(key, value.strip())
            continue
        if not line or line.startswith("!"):
            continue
        tokens = line.split("\t")
        if len(tokens) != 4:
            raise ValueError(f"Line {number}: {len(tokens)} columns instead of 4")

        if line.startswith("*"):
            if any(token in ("*^", "*v", "*+", "*x") for token in tokens):
                raise ValueError(f"Line {number}: a voice splits or moves")
            if tokens[0].startswith("*I") and tokens[0][2:] in VOICES:
                columns = [VOICES.index(token[2:]) for token in tokens]
            if match := re.fullmatch(r"\*M(\d+)/(\d+)", tokens[0]):
                metres.append((max(ends), Fraction(int(match[1]) * STEPS_PER_WHOLE, int(match[2]))))
            continue
        if line.startswith("="):
            if len(set(ends)) > 1:
                raise ValueError(f"Line {number}: the voices don't reach the bar line together")
            if not barlines or barlines[-1] != ends[0]:
                barlines.append(ends[0])
            continue

        if columns is None or sorted(columns) != [0, 1, 2, 3]:
            raise ValueError("The four voices aren't labelled")
        if set(tokens) == {"."}:
            continue  # every voice is held, so nothing happens
        now = min(ends)
        for voice, token in zip(columns, tokens):
            if token == ".":
                if ends[voice] <= now:
                    raise ValueError(f"Line {number}: a voice has nothing to hold")
                continue
            if ends[voice] != now:
                raise ValueError(f"Line {number}: a note starts before the last one ends")
            length, pitch = parse_duration(token), parse_pitch(token)
            if tied[voice]:
                last = voices[voice][-1]
                if last.pitch != pitch or not ("_" in token or "]" in token):
                    raise ValueError(f"Line {number}: a tie doesn't continue")
                last.length += length
                last.fermata |= ";" in token
            else:
                if "_" in token or "]" in token:
                    raise ValueError(f"Line {number}: a tie ends without starting")
                voices[voice].append(Note(now, length, pitch, ";" in token))
            tied[voice] = "[" in token or "_" in token
            ends[voice] = now + length

    if len(set(ends)) > 1 or not ends[0]:
        raise ValueError("The voices don't end together")
    if any(tied):
        raise ValueError("The last note is tied to nothing")
    return Chorale(voices, barlines, metres, ends[0], info)


def read_kern(path: Path) -> Chorale:
    return parse_kern(Path(path).read_text(encoding="utf-8"))
