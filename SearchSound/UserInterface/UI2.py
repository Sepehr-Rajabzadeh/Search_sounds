import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # add project root to import path

import threading
import traceback
from pathlib import Path
import pprint
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import numpy as np
import time
import logging

# optional playback backend
try:
    import pygame
    pygame.mixer.init()
except Exception:
    pygame = None

# project modules
from CoreEngine.asr_engine import ASREngine
from CoreEngine.embedding_engine import EmbeddingEngine
from CoreEngine.index_engine import IndexEngine
from CoreEngine.highlight_engine import HighlightEngine
from DataLayer.db_handler import DatabaseHandler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SoundReco.UI")

OUTPUT_DIR = Path("outputs")
HIGHLIGHTS_DIR = OUTPUT_DIR / "highlights"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
HIGHLIGHTS_DIR.mkdir(parents=True, exist_ok=True)


class UIState:
    def __init__(self):
        self.audio_path: str | None = None
        self.file_rowid: int | None = None
        self.transcript_segments: list[dict] = []
        self.index_built: bool = False


class SoundRecoUI(tk.Frame):
    def __init__(self, master):
        super().__init__(master)
        master.title("SoundReco")
        master.geometry("1000x700")
        self.grid(sticky="nsew")
        self.master = master
        self.state = UIState()

        # core modules + DB (ensure DB path configured in db_handler)
        self.db = DatabaseHandler()
        self.asr = ASREngine()
        self.embed = EmbeddingEngine()

        # detect embedding dimension with fallbacks
        dim = getattr(self.embed, "dimension", None) or getattr(self.embed, "dim", None) or 384

        # index initialization with signature fallbacks
        try:
            self.index = IndexEngine(dimension=dim)
        except TypeError:
            try:
                self.index = IndexEngine(dim)
            except Exception:
                self.index = IndexEngine(dim)
        self.hl = HighlightEngine(output_dir=str(OUTPUT_DIR))

        # map displayed search results: tree_item -> metadata
        self._item_meta: dict = {}

        self._build_ui()
        self._bind_shortcuts()

    # ---------------- UI layout ----------------
    def _build_ui(self):
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        ttk.Button(top, text="Open Audio...", command=self.on_upload).pack(side="left")
        self.lbl_file = ttk.Label(top, text="No file selected")
        self.lbl_file.pack(side="left", padx=8)
        self.btn_process = ttk.Button(top, text="Process (ASR → Embed → Index)", command=self.on_process)
        self.btn_process.pack(side="right")

        self.progress = ttk.Progressbar(self, mode="determinate")
        self.progress.grid(row=1, column=0, sticky="ew", padx=8, pady=(0,8))

        main = ttk.Panedwindow(self, orient="horizontal")
        main.grid(row=2, column=0, sticky="nsew", padx=8, pady=8)
        self.rowconfigure(2, weight=1)
        self.columnconfigure(0, weight=1)

        # left: transcript area
        left = ttk.Frame(main)
        main.add(left, weight=3)
        ttk.Label(left, text="Transcript").pack(anchor="w")
        self.txt_transcript = tk.Text(left, wrap="word", height=20)
        self.txt_transcript.pack(fill="both", expand=True)
        btn_frame = ttk.Frame(left)
        btn_frame.pack(fill="x")
        ttk.Button(btn_frame, text="Highlight Selected Line", command=self.on_highlight_selected).pack(side="left")
        ttk.Button(btn_frame, text="Export Transcript to DB", command=self.on_export_transcript).pack(side="left", padx=6)

        # right: search & results
        right = ttk.Frame(main)
        main.add(right, weight=2)
        ttk.Label(right, text="Semantic Search").pack(anchor="w")
        search_row = ttk.Frame(right)
        search_row.pack(fill="x", pady=(4,8))
        self.ent_query = ttk.Entry(search_row)
        self.ent_query.pack(side="left", fill="x", expand=True)
        ttk.Button(search_row, text="Search", command=self.on_search).pack(side="left", padx=6)

        cols = ("text", "start", "end", "play")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", selectmode="browse", height=18)
        for c in cols:
            self.tree.heading(c, text=c.capitalize())
            self.tree.column(c, width=300 if c == "text" else 80)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", self.on_result_double)

        self.status = ttk.Label(self, text="Ready")
        self.status.grid(row=3, column=0, sticky="ew", padx=8, pady=(0,8))

    def _bind_shortcuts(self):
        self.master.bind("<Control-o>", lambda e: self.on_upload())
        self.master.bind("<Control-f>", lambda e: self.ent_query.focus_set())

    # ---------------- thread-safe UI updates ----------------
    def _safe_update_status(self, text: str):
        try:
            self.master.after(0, lambda: self.status.config(text=text))
        except Exception:
            pass

    def _safe_set_progress(self, pct: float, text: str | None = None):
        def _do():
            self.progress["value"] = pct
            if text is not None:
                self.status.config(text=text)
        try:
            self.master.after(0, _do)
        except Exception:
            pass

    # ---------------- upload & probe ----------------
    def on_upload(self):
        p = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.mp3 *.m4a *.flac")])
        if not p:
            return
        p = Path(p).resolve()
        if not p.exists():
            messagebox.showerror("File error", f"Selected file not found: {p}")
            return
        self.state.audio_path = str(p)
        self.lbl_file.config(text=p.name)
        self._safe_update_status(f"Selected: {p.name}")
        threading.Thread(target=self._probe_and_show_duration, daemon=True).start()

    def _probe_and_show_duration(self):
        try:
            if not self.state.audio_path:
                return
            dur = self._probe_duration(self.state.audio_path) or 0.0
            name = Path(self.state.audio_path).name
            self._safe_update_status(f"Selected: {name} — {dur:.2f}s")
        except Exception:
            self._safe_update_status("Selected (duration unknown)")

    # ---------------- adapters to core APIs ----------------
    def _db_register_file(self, path: str, duration: float = 0.0):
        db = self.db
        candidates = [
            ("add_audio_file", (path, duration)),
            ("register_file_from_path", (path,)),
            ("add_audio_from_path", (path,)),
            ("register_file", (path,)),
        ]
        for name, args in candidates:
            if hasattr(db, name):
                try:
                    res = getattr(db, name)(*args)
                    if res:
                        return int(res)
                except Exception:
                    continue
        if hasattr(db, "add_audio_file"):
            try:
                return int(db.add_audio_file(path, duration))
            except Exception:
                pass
        raise RuntimeError("DB: no register method found or failed")

    def _asr_transcribe(self, path: str):
        asr = self.asr
        for name in ("transcribe", "transcribe_file", "recognize"):
            if hasattr(asr, name):
                return getattr(asr, name)(path)
        raise RuntimeError("ASR engine has no supported transcribe method")

    def _embed_encode(self, texts: list):
        emb = self.embed
        if hasattr(emb, "encode_texts"):
            try:
                return emb.encode_texts(texts)
            except TypeError:
                return emb.encode_texts(texts)
        if hasattr(emb, "encode"):
            try:
                return emb.encode(texts)
            except TypeError:
                return emb.encode(texts)
        raise RuntimeError("Embedding engine has no supported encode method")

    def _get_index_ntotal(self) -> int:
        idx = self.index
        try:
            inner = getattr(idx, "index", None)
            if inner is not None and hasattr(inner, "ntotal"):
                return int(inner.ntotal)
            if hasattr(idx, "ntotal"):
                return int(getattr(idx, "ntotal"))
            if hasattr(idx, "count"):
                return int(idx.count())
            if hasattr(idx, "size"):
                return int(idx.size())
        except Exception:
            pass
        return 0

    def _index_add_vectors(self, ids: list[str], embeddings: np.ndarray) -> bool:
        idx = self.index
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        try:
            if hasattr(idx, "build_index"):
                idx.build_index(arr, ids)
            elif hasattr(idx, "add_embeddings"):
                idx.add_embeddings(arr, ids)
            else:
                inner = getattr(idx, "index", None)
                import faiss
                faiss.normalize_L2(arr)
                if inner is not None:
                    inner.add(arr)
                elif isinstance(idx, faiss.Index):
                    idx.add(arr)
                else:
                    inner = faiss.IndexFlatIP(arr.shape[1])
                    faiss.normalize_L2(arr)
                    inner.add(arr)
                    try:
                        idx.index = inner
                    except Exception:
                        pass
            if hasattr(self.index, "save"):
                try:
                    self.index.save()
                except Exception:
                    pass
            return self._get_index_ntotal() > 0
        except Exception as e:
            logger.debug("index add failed: %s", e)
            return False

    # ---------------- DB wrappers ----------------
    def _db_add_segments(self, file_rowid: int, segment: dict):
        db = self.db
        if isinstance(segment, str):
            seg = {"start": 0.0, "end": 0.0, "text": segment}
        elif isinstance(segment, dict):
            seg = {
                "start": float(segment.get("start", 0.0)),
                "end": float(segment.get("end", 0.0)),
                "text": str(segment.get("text", "") or "")
            }
        else:
            seg = {"start": 0.0, "end": 0.0, "text": str(segment)}
        try:
            if hasattr(db, "add_segments"):
                r = db.add_segments(file_rowid, [seg])
                if r:
                    return [int(x) for x in r]
        except Exception as e:
            logger.debug("db.add_segments failed: %s", e)
        try:
            if hasattr(db, "add_segment"):
                r = db.add_segment(file_rowid, seg)
                if r:
                    return [int(r)]
        except Exception as e:
            logger.debug("db.add_segment failed: %s", e)
        try:
            if hasattr(db, "add_transcript"):
                r = db.add_transcript(file_rowid, seg["text"], seg["start"], seg["end"])
                if isinstance(r, list):
                    return [int(x) for x in r]
                if r:
                    return [int(r)]
        except Exception as e:
            logger.debug("db.add_transcript failed: %s", e)
        raise RuntimeError("DB: cannot add segments")

    def _db_add_embedding(self, audio_id: int, vector: np.ndarray, segment_id: int | None = None, emb_index: str | None = None):
        db = self.db
        try:
            vec = np.asarray(vector, dtype=np.float32)
        except Exception as e:
            logger.debug("vector->ndarray failed: %s", e)
            return None
        try:
            return int(db.add_embedding(int(audio_id), vec, segment_id=segment_id, emb_index=emb_index))
        except TypeError:
            try:
                return int(db.add_embedding(int(audio_id), vec))
            except Exception as e:
                logger.debug("db.add_embedding fallback failed: %s", e)
                return None
        except Exception as e:
            logger.debug("db.add_embedding failed: %s", e)
            return None

    def _db_add_transcript(self, file_rowid: int, segments: list):
        inserted = []
        if not segments:
            return inserted
        try:
            if hasattr(self.db, "add_segments"):
                ids = self.db.add_segments(file_rowid, segments)
                return [int(x) for x in ids]
        except Exception as e:
            logger.debug("db.add_segments failed: %s", e)
        for s in segments:
            try:
                ids = self._db_add_segments(file_rowid, s)
                if ids:
                    inserted.extend([int(x) for x in ids])
            except Exception as e:
                logger.debug("per-segment insert failed: %s", e)
        return inserted

    # ---------------- processing pipeline ----------------
    def on_process(self):
        if not self.state.audio_path:
            messagebox.showwarning("No file", "Please upload an audio file first.")
            return
        self.btn_process.config(state="disabled")
        threading.Thread(target=self._process_pipeline, daemon=True).start()

    def _process_pipeline(self):
        try:
            self._safe_set_progress(0, "Registering file")
            if not self.state.audio_path or not Path(self.state.audio_path).exists():
                self._safe_update_status("Audio missing")
                self.master.after(0, lambda: self.btn_process.config(state="normal"))
                return

            duration = self._probe_duration(self.state.audio_path) or 0.0
            try:
                file_rowid = self._db_register_file(self.state.audio_path, duration)
            except Exception as e:
                traceback.print_exc()
                self._safe_update_status(f"DB register failed: {e}")
                self.master.after(0, lambda: self.btn_process.config(state="normal"))
                return
            self.state.file_rowid = int(file_rowid)
            logger.info("Registered file -> id=%s path=%s", self.state.file_rowid, self.state.audio_path)

            # ASR
            self._safe_set_progress(10, "Running ASR")
            try:
                asr_out = self._asr_transcribe(self.state.audio_path)
            except Exception as e:
                traceback.print_exc()
                self._safe_update_status(f"ASR failed: {e}")
                self.master.after(0, lambda: self.btn_process.config(state="normal"))
                return

            segments = self._normalize_asr_output(asr_out)
            self.state.transcript_segments = segments
            logger.info("ASR segments count: %d", len(segments))
            pprint.pprint(segments[:8])
            self.master.after(0, self._render_transcript)

            # embeddings
            self._safe_set_progress(40, "Encoding embeddings")
            texts = [s.get("text", "") for s in segments if (s.get("text", "") or "").strip() != ""]
            embeddings = None
            if texts:
                try:
                    embeddings = self._embed_encode(texts)
                    embeddings = np.asarray(embeddings, dtype=np.float32)
                    logger.info("Embeddings shape: %s", embeddings.shape)
                except Exception as e:
                    traceback.print_exc()
                    self._safe_update_status(f"Embedding failed: {e}")
                    embeddings = None

            # store segments, embeddings, and build index
            self.state.index_built = False
            if embeddings is not None and len(embeddings) > 0:
                batch_vecs = []
                batch_ids = []
                for idx, vec in enumerate(embeddings):
                    seg_obj = segments[idx]
                    try:
                        seg_rowids = self._db_add_segments(self.state.file_rowid, seg_obj)
                        logger.debug("seg_rowids returned: %s", seg_rowids)
                    except Exception as e:
                        logger.debug("add segment failed: %s", e)
                        seg_rowids = []

                    seg_rowid = None
                    if isinstance(seg_rowids, (list, tuple)) and len(seg_rowids) > 0:
                        try:
                            seg_rowid = int(seg_rowids[0])
                        except Exception:
                            seg_rowid = None
                    elif isinstance(seg_rowids, (int, str)):
                        try:
                            seg_rowid = int(seg_rowids)
                        except Exception:
                            seg_rowid = None

                    if not seg_rowid or seg_rowid <= 0:
                        logger.debug("invalid seg_rowid; skipping: %s", seg_rowid)
                        continue

                    emb_index = f"{self.state.file_rowid}_{idx}"
                    try:
                        vec_arr = np.asarray(vec, dtype=np.float32).reshape(-1)
                    except Exception as e:
                        logger.debug("embedding -> ndarray failed: %s", e)
                        continue

                    emb_rowid = self._db_add_embedding(self.state.file_rowid, vec_arr, segment_id=seg_rowid, emb_index=emb_index)
                    logger.debug("db.add_embedding returned: %s for seg %s", emb_rowid, seg_rowid)

                    batch_vecs.append(vec_arr)
                    batch_ids.append(emb_index)
                    self._item_meta[f"{self.state.file_rowid}_{idx}"] = {
                        "file_id": int(self.state.file_rowid),
                        "start": float(seg_obj.get("start", 0.0)),
                        "end": float(seg_obj.get("end", 0.0)),
                        "text": seg_obj.get("text", ""),
                        "segment_rowid": int(seg_rowid)
                    }

                if batch_vecs and batch_ids:
                    try:
                        stacked = np.vstack(batch_vecs).astype(np.float32)
                        ok = self._index_add_vectors(batch_ids, stacked)
                        if ok:
                            self.state.index_built = True
                            logger.info("Index built/updated; ntotal=%s", self._get_index_ntotal())
                        else:
                            logger.debug("index add returned False")
                    except Exception as e:
                        logger.debug("batch index add exception: %s", e)
            else:
                logger.debug("No embeddings produced; skipping index stage")

            # persist transcript segments (best-effort)
            try:
                seg_ids = self._db_add_transcript(self.state.file_rowid, self.state.transcript_segments)
                logger.debug("persisted transcript ids: %s", seg_ids[:8])
            except Exception as e:
                logger.debug("persist transcript failed: %s", e)

            self._safe_set_progress(100, "Done")
            self._safe_update_status("Processing complete")
        except Exception:
            traceback.print_exc()
            self._safe_update_status("Processing failed")
        finally:
            self.master.after(0, lambda: self.btn_process.config(state="normal"))

    # ---------------- transcript normalization & render ----------------
    def _normalize_asr_output(self, asr_out):
        if isinstance(asr_out, str):
            return [{"start": 0.0, "end": 0.0, "text": asr_out}]
        if hasattr(asr_out, "to_dict"):
            try:
                rows = asr_out.to_dict(orient="records")
                return [{"start": float(r.get("start", 0.0)), "end": float(r.get("end", 0.0)), "text": r.get("text", "")} for r in rows]
            except Exception:
                pass
        if isinstance(asr_out, list):
            res = []
            for s in asr_out:
                if isinstance(s, dict):
                    res.append({"start": float(s.get("start", 0.0)), "end": float(s.get("end", 0.0)), "text": s.get("text", "")})
                else:
                    res.append({"start": 0.0, "end": 0.0, "text": str(s)})
            return res
        if isinstance(asr_out, dict) and "segments" in asr_out:
            return [{"start": float(s.get("start", 0.0)), "end": float(s.get("end", 0.0)), "text": s.get("text", "")} for s in asr_out["segments"]]
        return [{"start": 0.0, "end": 0.0, "text": str(asr_out)}]

    def _render_transcript(self):
        self.txt_transcript.delete(1.0, tk.END)
        for i, s in enumerate(self.state.transcript_segments):
            line = f"[{i}] {s['start']:.2f}-{s['end']:.2f}: {s['text']}\n"
            self.txt_transcript.insert(tk.END, line)

    # ---------------- export / highlight ----------------
    def on_export_transcript(self):
        if not self.state.file_rowid:
            messagebox.showwarning("No file", "No processed file to export transcript for.")
            return
        try:
            ids = self._db_add_transcript(self.state.file_rowid, self.state.transcript_segments)
            self._safe_update_status(f"Transcript exported to DB ({len(ids)} segments)")
        except Exception as e:
            messagebox.showerror("DB Error", str(e))

    def on_highlight_selected(self):
        # cursor-based highlight from transcript text area
        try:
            idx = int(self.txt_transcript.index("insert").split(".")[0]) - 1
            seg = self.state.transcript_segments[idx]
        except Exception:
            messagebox.showinfo("Select", "Place cursor on the transcript line you want to highlight.")
            return

        start, end = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        self._start_highlight_thread(start, end, seg.get("text", ""))

    def on_result_double(self, event):
        # double click on search result - extract highlighted segment
        sel = self.tree.selection()
        if not sel:
            return
        item = sel[0]
        meta = self._item_meta.get(item) or self._item_meta.get(self.tree.item(item, "values")[0]) or None
        if meta is None:
            messagebox.showinfo("No data", "No timing information available for this result.")
            return

        start = float(meta.get("start", 0.0))
        end = float(meta.get("end", 0.0))
        text = meta.get("text", "")
        self._start_highlight_thread(start, end, text)

    def _start_highlight_thread(self, start: float, end: float, text: str):
        # run extraction in background to avoid UI blocking
        if not self.state.audio_path or not Path(self.state.audio_path).exists():
            messagebox.showerror("Audio missing", "Original audio file not found.")
            return
        threading.Thread(target=self._do_extract_and_notify, args=(self.state.audio_path, start, end, text), daemon=True).start()

    def _do_extract_and_notify(self, audio_path: str, start: float, end: float, text: str):
        try:
            # compute safe start/end and extract clip
            dur = self._probe_duration(audio_path) or 0.0
            safe_start = max(0.0, float(start))
            safe_end = min(float(end), dur) if dur and dur > 0 else float(end)
            if safe_start >= safe_end:
                safe_end = min(dur, safe_start + 0.5) if dur and dur > 0 else safe_start + 0.5
            base = Path(audio_path).stem
            out_name = f"{base}_{int(safe_start*1000)}_{int(safe_end*1000)}.mp3"
            HIGHLIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = self.hl.extract_segment(audio_path, safe_start, safe_end, output_name=out_name)
            if out_path:
                logger.info("Highlight extracted -> %s", out_path)
                self.master.after(0, lambda: messagebox.showinfo("Highlight saved", f"Saved highlight: {out_path}"))
            else:
                logger.warning("Highlight extraction returned None")
                self.master.after(0, lambda: messagebox.showwarning("Highlight", "Could not extract highlight (check logs)."))
        except Exception as e:
            logger.exception("Error extracting highlight: %s", e)
            self.master.after(0, lambda: messagebox.showerror("Highlight Error", str(e)))

    # ---------------- search ----------------
    def on_search(self):
        q = self.ent_query.get().strip()
        if not q:
            return
        self._safe_update_status("Searching...")
        threading.Thread(target=self._search_thread, args=(q,), daemon=True).start()

    def _resolve_index_result(self, id_or_idx):
        try:
            if isinstance(id_or_idx, (int, np.integer)):
                if hasattr(self.index, "id_map") and isinstance(getattr(self.index, "id_map"), dict):
                    id_str = self.index.id_map.get(int(id_or_idx), str(id_or_idx))
                else:
                    id_str = str(id_or_idx)
            else:
                id_str = str(id_or_idx)

            # check in-memory mapping first
            if id_str in self._item_meta:
                meta = self._item_meta[id_str]
                return {
                    "text": meta.get("text"),
                    "start": meta.get("start"),
                    "end": meta.get("end"),
                    "audio_id": meta.get("file_id"),
                    "score": None
                }

            # try DB mapping API if available
            try:
                if hasattr(self.db, "map_embedding_indices_to_segments"):
                    mapped = self.db.map_embedding_indices_to_segments([id_or_idx])
                    if mapped and mapped[0]:
                        m = mapped[0]
                        return {"text": m.get("text"), "start": m.get("start"), "end": m.get("end"), "audio_id": m.get("file_id"), "score": None}
            except Exception:
                pass

            # fallback: parse fileid_index style keys
            if "_" in id_str:
                parts = id_str.rsplit("_", 1)
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    file_id = int(parts[0]); seg_idx = int(parts[1])
                    try:
                        segs = self.db.get_transcripts(file_id)
                        if segs and seg_idx < len(segs):
                            r = segs[seg_idx]
                            return {"text": r[2], "start": float(r[3] or 0.0), "end": float(r[4] or 0.0), "audio_id": file_id, "score": None}
                    except Exception:
                        pass

            return {"text": id_str, "start": 0.0, "end": 0.0, "audio_id": None, "score": None}
        except Exception:
            return {"text": str(id_or_idx), "start": 0.0, "end": 0.0, "audio_id": None, "score": None}

    def _search_thread(self, q: str):
        try:
            nt = self._get_index_ntotal()
            logger.debug("search: index ntotal=%s", nt)
            if nt <= 0 and not hasattr(self.index, "search"):
                self._safe_update_status("Index not ready; process a file first.")
                self.master.after(0, lambda: messagebox.showwarning("Index missing", "Index not built or empty."))
                return

            arr = self._embed_encode([q])
            qvec = np.asarray(arr, dtype=np.float32)[0]
        except Exception:
            traceback.print_exc()
            self._safe_update_status("Failed to encode query")
            return

        try:
            if hasattr(self.index, "search"):
                res = self.index.search(qvec, top_k=10)
            elif hasattr(self.index, "query"):
                res = self.index.query(qvec, k=10)
            else:
                raise RuntimeError("Index has no search method")
        except Exception as e:
            traceback.print_exc()
            self._safe_update_status(f"Index search failed: {e}")
            return

        mapped = []
        try:
            if isinstance(res, tuple) and len(res) == 2:
                scores, indices = res
                scs = scores[0] if hasattr(scores, "__len__") and len(scores) > 0 else scores
                idxs = indices[0] if hasattr(indices, "__len__") and len(indices) > 0 else indices
                for sc, ii in zip(scs, idxs):
                    item = self._resolve_index_result(ii)
                    item["score"] = float(sc) if sc is not None else None
                    mapped.append(item)
            elif isinstance(res, list):
                for r in res:
                    if isinstance(r, tuple) and len(r) >= 2:
                        id_val, score = r[0], r[1]
                        item = self._resolve_index_result(id_val)
                        item["score"] = float(score) if score is not None else None
                        mapped.append(item)
                    else:
                        item = self._resolve_index_result(r)
                        mapped.append(item)
            else:
                for r in res:
                    item = self._resolve_index_result(r)
                    mapped.append(item)
        except Exception:
            traceback.print_exc()

        self.master.after(0, lambda: self._display_results(mapped))
        self._safe_update_status(f"Search done. {len(mapped)} results.")

    def _display_results(self, mapped: list[dict]):
        # display semantic results and store metadata per tree item
        self.tree.delete(*self.tree.get_children())
        self._item_meta.clear()
        for m in mapped:
            text = (m.get("text") or "")[:800]
            start = float(m.get("start") or 0.0)
            end = float(m.get("end") or 0.0)
            item = self.tree.insert("", "end", values=(text, f"{start:.2f}", f"{end:.2f}", "Play"))
            # store metadata keyed by tree item id
            self._item_meta[item] = {"text": text, "start": start, "end": end, "audio_id": m.get("audio_id"), "score": m.get("score")}
            # also keep a reverse map for common emb_index keys
            if isinstance(m.get("audio_id"), (str, int)):
                try:
                    emb_key = f"{m.get('audio_id')}_{int(start)}_{int(end)}"
                    self._item_meta[emb_key] = {"text": text, "start": start, "end": end, "audio_id": m.get("audio_id"), "score": m.get("score")}
                except Exception:
                    pass

    # ---------------- helpers ----------------
    def on_result_double_play(self, event):
        # compatibility wrapper for double-click play
        self.on_result_double(event)

    def on_result_context_play(self):
        sel = self.tree.selection()
        if not sel:
            return
        item = sel[0]
        meta = self._item_meta.get(item)
        if not meta:
            return
        start = float(meta.get("start", 0.0))
        end = float(meta.get("end", 0.0))
        self._start_highlight_thread(start, end, meta.get("text", ""))

    def _play_clip(self, path: str):
        if pygame is None:
            messagebox.showwarning("Playback", "Playback backend not available (pygame missing).")
            return
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
        except Exception:
            traceback.print_exc()
            messagebox.showerror("Playback error", "Could not play audio.")

    def _probe_duration(self, path: str):
        try:
            from pydub import AudioSegment
            return len(AudioSegment.from_file(path)) / 1000.0
        except Exception:
            pass
        try:
            import soundfile as sf
            info = sf.info(path)
            if getattr(info, "frames", None) and getattr(info, "samplerate", None):
                return float(info.frames) / float(info.samplerate)
        except Exception:
            pass
        try:
            if Path(path).suffix.lower() == ".wav":
                import wave
                with wave.open(path, "rb") as wf:
                    return wf.getnframes() / float(wf.getframerate())
        except Exception:
            pass
        return None


def main():
    root = tk.Tk()
    app = SoundRecoUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
