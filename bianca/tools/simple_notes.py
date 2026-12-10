from datetime import datetime
from pathlib import Path
from agent_mini.tools import Tool, Tools


DEFAULT_NOTES_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "notes.txt"


def append_note(note_text: str, notes_path: Path = DEFAULT_NOTES_PATH) -> str:
    """Append a timestamped note line to the local notes text file."""

    cleaned = " ".join(note_text.strip().split())
    if not cleaned:
        return "Error: Note text cannot be empty."

    notes_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    with notes_path.open("a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {cleaned}\n")

    return f"Saved note to {notes_path.name}: {cleaned}"


def build_write_note_tool(notes_path: Path = DEFAULT_NOTES_PATH) -> Tool:
    """Create an agent-mini Tool definition that appends a note to a text file."""

    def _call(args: dict) -> str:
        note = args.get("note", "")
        if not isinstance(note, str):
            return "Error: 'note' must be a string."
        return append_note(note, notes_path=notes_path)

    definition = {
        "type": "function",
        "function": {
            "name": "write_note",
            "description": (
                "Save a note or reminder right now to Bianca's local notes file. "
                "Call this immediately when asked to take a note, jot something down,"
                "or save a reminder for a future day or time—include any mentioned day "
                "or time inside the note text rather than waiting."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {
                        "type": "string",
                        "description": "The text of the note to save.",
                    }
                },
                "required": ["note"],
            },
        },
    }

    return Tool(definition=definition, call=_call)


def register_notes_tool(tools_registry: Tools, notes_path: Path = DEFAULT_NOTES_PATH) -> Tools:
    """Attach the write_note tool to an agent-mini Tools instance."""

    note_tool = build_write_note_tool(notes_path=notes_path)

    # agent-mini's Tools stores registered Tool objects by name (e.g. _tools dict).
    # Setting both ensures it works whether accessed via registry lookup or execution.
    if hasattr(tools_registry, "_tools") and isinstance(tools_registry._tools, dict):
        tools_registry._tools["write_note"] = note_tool

    return tools_registry