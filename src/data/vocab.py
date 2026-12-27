"""
Turn chorales into tokens and back. There are two vocabularies, and every model says which one it uses.

Version 1 (the model on the website): 0 is padding, 1 is a rest, and pitches start at 2. Each 16th note is four
tokens: soprano, alto, tenor, bass. A repeated note looks like a held one.

Version 2: a pitch is always a new note, HOLD keeps it sounding, and END closes the piece. The first token tells
the metre and where in the bar the piece starts.
"""

PAD_PITCH = 0
REST_PITCH = -1

# Version 2
PAD, REST, HOLD, END = range(4)
# Length of the bar and place of the first note in it, in 16th notes
START_FORMS = [(16, 12), (16, 0), (16, 8), (12, 8), (12, 0), (24, 0)]
FIRST_START = 4
FIRST_PITCH = FIRST_START + len(START_FORMS)
LOWEST_PITCH, HIGHEST_PITCH = 30, 87  # the chorales' range, with six semitones on each side for transposing


def encode_pitch(pitch: int, min_pitch: int):
    if pitch == REST_PITCH:
        return 1
    elif pitch == PAD_PITCH:
        return PAD_PITCH
    else:
        return pitch - min_pitch + 2


def get_vocab_size(min_pitch: int, max_pitch: int, vocabulary: int = 1):
    return max_pitch - min_pitch + 1 + (FIRST_PITCH if vocabulary == 2 else 2)


def start_token(bar_length: int, place: int) -> int:
    if (bar_length, place) not in START_FORMS:
        raise ValueError(f"No start token for a bar of {bar_length} steps that starts at step {place}")
    return FIRST_START + START_FORMS.index((bar_length, place))


def encode_chorale(pitches: list, starts: list, bar_length: int, place: int, lowest_pitch: int = LOWEST_PITCH) -> list[int]:
    """Version 2 tokens of a whole piece."""
    tokens = [start_token(bar_length, place)]
    for step, (step_pitches, step_starts) in enumerate(zip(pitches, starts)):
        for pitch, new in zip(step_pitches, step_starts):
            if pitch == REST_PITCH:
                tokens.append(REST)
            elif new:
                tokens.append(FIRST_PITCH + pitch - lowest_pitch)
            elif step == 0:
                raise ValueError("The piece starts in the middle of a note")
            else:
                tokens.append(HOLD)
    return tokens + [END]


def decode_chorale(tokens: list[int], lowest_pitch: int = LOWEST_PITCH) -> tuple[list[list[int]], list[list[bool]]]:
    """Pitch of each voice at each step, and whether a note starts there. Stops at END or at an unfinished step."""
    body = tokens[1:]
    if END in body:
        body = body[:body.index(END)]
    pitches, starts = [], []
    for index in range(0, len(body) - 3, 4):
        previous = pitches[-1] if pitches else [REST_PITCH] * 4
        step = body[index:index + 4]
        pitches.append([before if token == HOLD else REST_PITCH if token < FIRST_PITCH else token - FIRST_PITCH + lowest_pitch
                        for token, before in zip(step, previous)])
        starts.append([token >= FIRST_PITCH for token in step])
    return pitches, starts


def impossible_tokens(tokens: list[int], allow_end: bool = True) -> list[int]:
    """Tokens that can't come next, whatever the music."""
    index = len(tokens) - 1  # without the start token
    blocked = [PAD, *range(FIRST_START, FIRST_PITCH)]
    if index < 4 or tokens[-4] == REST:
        blocked.append(HOLD)  # this voice has no note to hold
    if not allow_end or index < 4 or index % 4:
        blocked.append(END)  # only between steps
    return blocked
