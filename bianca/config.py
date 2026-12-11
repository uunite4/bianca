from pathlib import Path

# Step 1: Define project-relative model and data paths.
BASE_DIR = Path(__file__).resolve().parent.parent

# Step 2: Configure the Ollama model service.
OLLAMA_URL_BASE = "http://127.0.0.1:11434"
OLLAMA_URL_CHAT = "/api/chat"
LLM_MODEL = "bianca_v0.3"

# Step 3: Configure Kokoro voice generation.
KOKORO_MODEL_PATH = BASE_DIR / "models" / "kokoro" / "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_PATH = BASE_DIR / "models" / "kokoro" / "voices-v1.0.bin"
TTS_VOICE = "af_bella"
TTS_SPEED = 1.2
TTS_LANGUAGE = "en-us"
SENTENCE_PAUSE_SECONDS = 0.2
CLAUSE_PAUSE_SECONDS = 0.1    # after a chunk ending in , ; :
TTS_SAMPLE_RATE = 24000

# TTS speed once the LLM has finished writing (seconds of synthesis per
# second of audio). Your logs show about 0.65.
TTS_IDLE_RATIO = 0.5

# Start-gate: briefly buffer the first audio chunk to reduce gaps between chunks.
GATE_LOOKAHEAD_CHUNKS = 1
STREAM_OPEN_SECONDS = 0
START_MARGIN_SECONDS = -1.0
# A shorter cap improves time-to-first-audio but may increase the next pause.
MAX_START_WAIT_SECONDS = 0.25

# Step 4: Configure the Whisper speech-recognition models.
WHISPER_MODEL_SIZE = "base.en"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# Step 5: Configure wake-word recognition.
WAKEWORD_MODEL_PATH = BASE_DIR / "models" / "wakeword" / "bianca.onnx"

# Step 6: Configure microphone input.
MICROPHONE_ID = 1
SAMPLE_RATE = 48000
RECORDING_DURATION = 5

# Step 7: Configure follow-up listening.
FOLLOW_UP_TIMEOUT = 8.0

# Step 8: Configure CPU thread allocation.
# None = use the library default.
LLM_NUM_THREAD = 4
TTS_NUM_THREADS = 4

# Step 9: Configure interruption detection while Bianca speaks.
STOP_LISTENING_ENABLED = True
STOP_CALIBRATION_SECONDS = 1.6    # learn her own loudness first

STOP_LEVEL_MULTIPLIER = 1.5       # you must be this much louder than her echo

STOP_MIN_LEVEL = 0.02             # never trigger below this volume
STOP_MAX_LEVEL = 0.04

STOP_MAX_CAPTURE_SECONDS = 1.2    # longest clip sent to Whisper
STOP_MIN_CAPTURE_SECONDS = 0.8    # shortest clip sent to Whisper

STOP_SPEECH_FRAMES = 2            # loud frames in a row (80 ms each)
STOP_COOLDOWN_SECONDS = 1.0       # pause after a false alarm
STOP_DEBUG_LEVELS = False          # log the mic levels every 2 s

STOP_WHISPER_MODEL = "tiny.en"     # small, fast model just for stop phrases; None = reuse the main one
STOP_WHISPER_THREADS = 2           # CPU threads for it, so it can't hog the machine

GATE_POLL_SECONDS = 0.2     # how often the start gate re-checks while waiting
GATE_ASSUMED_CHARS = 60     # guess for the next sentence's length (see step 2)