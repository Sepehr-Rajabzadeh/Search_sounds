import sqlite3
import os


class DatabaseHandler:
    """SQLite DB handler for audio files and transcripts."""

    def __init__(self, db_path: str = "soundreco.db"):
        """Initialize DB and create tables."""
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Create tables if not exist."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute("""
        CREATE TABLE IF NOT EXISTS audio_files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT UNIQUE,
            duration REAL
        )
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS transcripts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            audio_id INTEGER,
            text TEXT,
            start_time REAL,
            end_time REAL,
            FOREIGN KEY(audio_id) REFERENCES audio_files(id)
        )
        """)

        conn.commit()
        conn.close()
        print(f"Database initialized at {self.db_path}")

    # ---------------- AUDIO FILES ----------------
    def add_audio_file(self, file_path: str, duration: float) -> int:
        """Insert audio file, return ID."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute(
            "INSERT OR IGNORE INTO audio_files (file_path, duration) VALUES (?, ?)",
            (file_path, duration)
        )
        conn.commit()

        cur.execute("SELECT id FROM audio_files WHERE file_path=?", (file_path,))
        row = cur.fetchone()
        conn.close()

        file_id = row[0] if row else None
        print(f"add_audio_file: path={file_path}, duration={duration}, id={file_id}")
        return file_id

    def get_audio_file(self, file_id: int):
        """Fetch audio file by ID."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT * FROM audio_files WHERE id=?", (file_id,))
        row = cur.fetchone()
        conn.close()
        print(f"get_audio_file({file_id}) -> {row}")
        return row

    # ---------------- TRANSCRIPTS ----------------
    def add_transcript(self, audio_id: int, text: str, start_time: float, end_time: float) -> int:
        """Insert transcript, return row ID."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute(
            "INSERT INTO transcripts (audio_id, text, start_time, end_time) VALUES (?, ?, ?, ?)",
            (audio_id, text, start_time, end_time)
        )
        rowid = cur.lastrowid
        conn.commit()
        conn.close()

        print(f"add_transcript: audio_id={audio_id}, text='{text[:40]}', rowid={rowid}, start={start_time}, end={end_time}")
        return rowid

    def get_transcripts_by_audio(self, audio_id: int):
        """Fetch all transcripts for an audio file."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT * FROM transcripts WHERE audio_id=?", (audio_id,))
        rows = cur.fetchall()
        conn.close()
        print(f"get_transcripts_by_audio({audio_id}) -> {len(rows)} rows")
        return rows

    def get_transcript(self, transcript_id: int):
        """Fetch transcript by ID."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT * FROM transcripts WHERE id=?", (transcript_id,))
        row = cur.fetchone()
        conn.close()
        print(f"get_transcript({transcript_id}) -> {row}")
        return row
