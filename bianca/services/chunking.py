import re

# Chunks shorter than this get merged into the next sentence, so Bianca
# never speaks tiny fragments like "Sure!" or "Dr." on their own.
MIN_CHUNK_CHARS = 24

# Long chunks take too long to synthesize while the LLM is still running
# (TTS is close to real time then), which leaves silence in the middle of
# the reply. Anything longer than this is split at a comma, colon, etc.
MAX_CHUNK_CHARS = 80

# The first chunk decides how soon she starts talking, so a long first
# sentence is split at its commas into pieces of about this size.
FIRST_CHUNK_MAX_CHARS = 50

FIRST_CLAUSE_MIN_CHARS = 8

_CLAUSE_BOUNDARY = re.compile(r"(?<=[,;:])\s+")

# A boundary is whitespace after . ! ? or a line break.
# "3.5" isn't split because there's no whitespace after the dot.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")

_MARKDOWN = re.compile(r"[*_`#>]+")


def clean_for_speech(text: str) -> str:
    """Remove markdown symbols the TTS would stumble over."""

    # Step 1: Remove Markdown symbols that should not be spoken.
    text = _MARKDOWN.sub("", text)
    # Step 2: Remove list markers and normalize whitespace.
    text = re.sub(r"(^|\n)\s*[-•]\s+", r"\1", text)

    return " ".join(text.split())


def split_long_chunk(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """
    Split text longer than `limit` at clause boundaries (after , ; :).
    A clause is never cut in the middle.
    """

    # Step 3: Return short text unchanged.
    if len(text) <= limit:
        return [text]

    pieces = []
    current = ""

    # Step 4: Build groups without splitting in the middle of a clause.
    for clause in _CLAUSE_BOUNDARY.split(text):
        candidate = f"{current} {clause}".strip()

        if current and len(candidate) > limit:
            pieces.append(current)
            current = clause
        else:
            current = candidate

    if current:
        pieces.append(current)

    # A tiny last piece sounds abrupt, so merge it into the previous one.
    # Step 5: Merge a tiny final piece into the previous one.
    if len(pieces) > 1 and len(pieces[-1]) < MIN_CHUNK_CHARS:
        last = pieces.pop()
        pieces[-1] = f"{pieces[-1]} {last}"

    return pieces

async def sentence_stream(pieces):
    """
    Convert streamed text into speakable chunks, releasing the first
    clause early when possible.
    """

    buffer = ""
    pending = ""
    first_chunk = True

    # Step 6: Accumulate incoming LLM text until punctuation is complete.
    async for piece in pieces:
        buffer += piece

        while True:
            # Release the opening clause as soon as its comma arrives.
            if first_chunk and len(buffer) >= FIRST_CLAUSE_MIN_CHARS:
                clause_match = _CLAUSE_BOUNDARY.search(buffer)
                if clause_match is not None:
                    if pending:
                        first_chunk = False
                        first_sentence = pending
                        pending = ""
                        yield first_sentence
                        continue

                    clause_text = clean_for_speech(
                        buffer[:clause_match.start()]
                    )
                    if len(clause_text) >= FIRST_CLAUSE_MIN_CHARS:
                        buffer = buffer[clause_match.end():]
                        first_chunk = False
                        for chunk in split_long_chunk(
                            clause_text,
                            FIRST_CHUNK_MAX_CHARS,
                        ):
                            yield chunk
                        continue

            match = _BOUNDARY.search(buffer)

            if match is None:
                break

            sentence = clean_for_speech(buffer[:match.start()])
            buffer = buffer[match.end():]

            if not sentence:
                continue

            # Step 8: Merge short completed sentences into speakable chunks.
            pending = f"{pending} {sentence}".strip()

            if len(pending) >= MIN_CHUNK_CHARS:
                limit = (
                    FIRST_CHUNK_MAX_CHARS if first_chunk else MAX_CHUNK_CHARS
                )
                first_chunk = False

                for piece in split_long_chunk(pending, limit):
                    yield piece

                pending = ""

    # The stream ended: speak whatever is left.
    # Step 9: Flush the remaining text when Ollama finishes.
    tail = clean_for_speech(f"{pending} {buffer}")

    if tail:
        limit = FIRST_CHUNK_MAX_CHARS if first_chunk else MAX_CHUNK_CHARS

        for piece in split_long_chunk(tail, limit):
            yield piece