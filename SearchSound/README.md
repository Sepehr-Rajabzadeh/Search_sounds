# SoundReco

SoundReco is an audio processing and semantic search system.  
It provides speech-to-text transcription, text embeddings, vector search, audio highlights extraction, and database storage with a simple GUI.

---

## Project Structure

```
SoundReco/
│
├── CoreEngine/             # Core processing engines
│   ├── asr_engine.py       # Whisper-based ASR (speech-to-text)
│   ├── embedding_engine.py # SentenceTransformer embeddings
│   ├── index_engine.py     # FAISS vector index management
│   ├── highlight_engine.py # Extract audio highlights
│   └── outputs/            # Temporary outputs (internal)
│
├── DataLayer/
│   └── db_handler.py       # SQLite handler for audio & transcripts
│
├── UserInterface/
│   ├── UI.py               # Old, deprecated
│   └── UI2.py              # Main GUI interface
│
├── outputs/                # Project outputs
│   ├── highlights/         # Saved audio highlights
│   ├── embeddings.npy      # Stored embeddings
│   ├── index.faiss         # FAISS index file
│   ├── index.faiss.ids.npy # ID mapping for FAISS
│   └── audio.mp3           # Example highlight
│
├── soundreco.db            # Main SQLite DB
├── project_data.db         # Optional/secondary DB
└── requirements.txt
```

---

## Features
- **ASR (Automatic Speech Recognition)**: Convert audio to text with timestamps using Whisper.  
- **Embeddings**: Generate semantic embeddings using SentenceTransformers.  
- **Vector Index**: Efficient similarity search with FAISS.  
- **Highlight Extraction**: Cut and export specific audio segments.  
- **Database Storage**: Manage audio metadata and transcripts in SQLite.  
- **GUI**: User interface for managing workflows (UI2.py).  

---

## Installation

```bash
git clone <repo_url>
cd SoundReco
pip install -r requirements.txt
```

---

## Usage

### 1. Transcribe audio
```python
from CoreEngine.asr_engine import ASREngine

engine = ASREngine(model_name="base")
df = engine.transcribe("audio.mp3", language="en")
engine.save_transcript(df, "outputs/transcript.json")
```

### 2. Generate embeddings
```python
from CoreEngine.embedding_engine import EmbeddingEngine

engine = EmbeddingEngine()
emb = engine.encode_texts(["sample text"])
```

### 3. Index & Search
```python
from CoreEngine.index_engine import IndexEngine
import numpy as np

engine = IndexEngine(dim=384)
engine.build_index(np.random.rand(10,384).astype("float32"), [f"text_{i}" for i in range(10)])
results = engine.search(np.random.rand(384).astype("float32"))
print(results)
```

### 4. Highlight audio
```python
from CoreEngine.highlight_engine import HighlightEngine

h = HighlightEngine()
h.extract_segment("audio.mp3", 5, 15)
```

### 5. Database operations
```python
from DataLayer.db_handler import DatabaseHandler

db = DatabaseHandler()
audio_id = db.add_audio_file("audio.mp3", 120.5)
db.add_transcript(audio_id, "Hello world", 0, 2.5)
```

---

## Requirements
See [requirements.txt](./requirements.txt).

---

## Notes
- Default DB: `soundreco.db`  
- Default FAISS index: `outputs/index.faiss`  
- Default embeddings: `outputs/embeddings.npy`  
- Default highlights folder: `outputs/highlights/`  

---

## License
This project is released under the MIT License.
