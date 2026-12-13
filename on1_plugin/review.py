"""The metadata popup: what the culler found, and which parts of it you want kept.

The command line writes everything it decides. That is right for a thousand-frame
overnight run and wrong for the handful of photographs you select in ON1, where the
point is to look at the suggestion before it touches the catalogue. So every field is a
checkbox, keywords and descriptions are editable, and nothing is written until the
Write button is pressed.

Analysis runs on a worker thread and streams into the list as it finishes, because the
first photograph should be reviewable while the twentieth is still being looked at.
"""

from dataclasses import dataclass, field, replace
from collections import OrderedDict
from pathlib import Path
from copy import deepcopy
from queue import Empty, Queue
from typing import Callable, Dict, List, Optional
import threading
import tkinter as tk
from tkinter import ttk, messagebox

from PIL import Image, ImageTk

try:
    from ..decision import DELETE, FAILED, KEEP, REVIEW, suggested_rating
    from ..models import CullResult
    from ..sidecars import WriteOptions, plan_sidecars, write_sidecar
except ImportError:
    from decision import DELETE, FAILED, KEEP, REVIEW, suggested_rating
    from models import CullResult
    from sidecars import WriteOptions, plan_sidecars, write_sidecar

try:
    from .resolve import ResolvedPhoto
except ImportError:
    from resolve import ResolvedPhoto

THUMBNAIL_SIZE = (460, 460)

DECISION_ICONS = {KEEP: "🟢", REVIEW: "🟡", DELETE: "🔴", FAILED: "⚫"}


@dataclass
class Entry:
    """One photograph in the popup, plus what the photographer has decided about it."""

    resolved: ResolvedPhoto
    result: Optional[CullResult] = None
    error: str = ""

    # Edited text, held here rather than in the widgets so switching photographs does
    # not throw away what you typed.
    keywords_text: str = ""
    description_text: str = ""
    choices: Dict[str, bool] = field(default_factory=dict)
    rating: str | int = 0
    replace_description: bool = False
    finished: bool = False

    @property
    def photo(self) -> Path:
        return self.resolved.photo

    @property
    def ready(self) -> bool:
        return self.result is not None and self.result.decision != FAILED


# The tickable fields, in the order they appear. The keys match WriteOptions.
FIELDS = [
    ("culler_keywords", "Culling keywords (PhotoCuller:Keep, confidence, issues)"),
    ("keywords", "Descriptive keywords"),
    ("description", "Description"),
    ("analysis", "Full analysis block"),
    ("rating", "Star rating (overwrites any existing rating)"),
]

# Proposed captions fill empty slots by default. Overwriting a populated caption is
# a separate affirmative choice for the selected photograph.
DEFAULT_CHOICES = {key: key != "rating" for key, _ in FIELDS}


def validated_rating(value):
    text = str(value).strip()
    if text not in {"0", "1", "2", "3", "4", "5"}:
        raise ValueError("Enter a whole-number rating from 0 to 5")
    return int(text)


def publish_selection(styles, tasks, stop, progress):
    """Preflight all chosen paths before publishing any result."""
    plans, errors = {}, {}
    paths = [result.filepath for result, _ in tasks]
    for style in styles:
        plans[style], errors[style] = plan_sidecars(paths, style)

    written, missing_on1, failed = 0, [], []
    attempted, total = 0, len(tasks) * len(styles)
    for result, options in tasks:
        for style in styles:
            if stop():
                return written, missing_on1, failed, total - attempted
            photo = result.filepath
            try:
                if photo in errors[style]:
                    failed.append(f"{photo.name} ({style}): {errors[style][photo]}")
                elif write_sidecar(result, style, options=options, destination=plans[style][photo]):
                    written += 1
                elif style == "on1" and not photo.with_suffix(".on1").exists():
                    missing_on1.append(photo.name)
                else:
                    failed.append(f"{photo.name} ({style}) could not be updated")
            except Exception as exc:
                failed.append(f"{photo.name} ({style}): {exc}")
            attempted += 1
            progress(attempted, total)
    return written, missing_on1, failed, 0



class ReviewWindow:
    def __init__(
        self,
        root: tk.Tk,
        entries: List[Entry],
        thumbnail_loader: Callable[[Path], Optional[Image.Image]],
    ):
        self.root = root
        self.entries = entries
        self.thumbnail_loader = thumbnail_loader
        self.current: Optional[Entry] = None
        self.analysis_done = False
        self.cancelled = threading.Event()
        self.cancel_writes = threading.Event()
        self.writing = False
        self.done_count = 0
        self.events = Queue()
        self.thumbnail_active = False
        self.thumbnails = OrderedDict()

        for entry in entries:
            entry.choices = dict(DEFAULT_CHOICES)

        root.title("PhotoCuller - review metadata")
        root.geometry("1120x720")
        root.minsize(900, 560)

        self._build_widgets()
        self._populate_list()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(50, self._drain_events)

    def post(self, callback, *args):
        if not self.cancelled.is_set():
            self.events.put((callback, args))

    def _drain_events(self):
        for _ in range(32):
            if self.cancelled.is_set():
                return
            try:
                callback, args = self.events.get_nowait()
            except Empty:
                break
            callback(*args)
        if not self.cancelled.is_set():
            self.root.after(50, self._drain_events)

    def close(self):
        self.cancelled.set()
        self.cancel_writes.set()
        self.root.destroy()

    def _cancel_clicked(self):
        if self.writing:
            self.cancel_writes.set()
            self.status.config(text="Stopping after the current sidecar")
        else:
            self.close()

    # ------------------------------------------------------------------ layout

    def _build_widgets(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        self.status = ttk.Label(outer, text="Starting analysis...")
        self.status.pack(anchor="w")

        self.progress = ttk.Progressbar(outer, mode="determinate", maximum=len(self.entries))
        self.progress.pack(fill="x", pady=(4, 10))

        panes = ttk.PanedWindow(outer, orient="horizontal")
        panes.pack(fill="both", expand=True)

        self.tree = ttk.Treeview(panes, columns=("write",), show="tree headings", height=20)
        self.tree.heading("#0", text="Photograph")
        self.tree.heading("write", text="Write")
        self.tree.column("#0", width=300, stretch=True)
        self.tree.column("write", width=60, anchor="center", stretch=False)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        panes.add(self.tree, weight=1)

        detail = ttk.Frame(panes, padding=(12, 0, 0, 0))
        panes.add(detail, weight=2)
        self._build_detail(detail)

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(10, 0))

        self.write_on1 = tk.BooleanVar(value=False)
        self.write_xmp = tk.BooleanVar(value=False)
        ttk.Label(footer, text="Write to:").pack(side="left")
        ttk.Checkbutton(footer, text=".on1 sidecar", variable=self.write_on1).pack(side="left", padx=6)
        ttk.Checkbutton(footer, text=".xmp sidecar", variable=self.write_xmp).pack(side="left", padx=6)

        self.write_button = ttk.Button(footer, text="Write metadata", command=self._write)
        self.write_button.pack(side="right")
        self.write_button.state(["disabled"])
        self.cancel_button = ttk.Button(footer, text="Cancel", command=self._cancel_clicked)
        self.cancel_button.pack(side="right", padx=6)
        ttk.Button(footer, text="Apply these ticks to all", command=self._apply_to_all).pack(
            side="right", padx=6
        )

    def _build_detail(self, parent: ttk.Frame):
        self.headline = ttk.Label(parent, text="", font=("", 15, "bold"))
        self.headline.pack(anchor="w")
        self.subline = ttk.Label(parent, text="", foreground="#666")
        self.subline.pack(anchor="w", pady=(0, 8))

        body = ttk.Frame(parent)
        body.pack(fill="both", expand=True)

        self.thumbnail_label = ttk.Label(body, anchor="center")
        self.thumbnail_label.pack(side="left", padx=(0, 12), anchor="n")

        fields = ttk.Frame(body)
        fields.pack(side="left", fill="both", expand=True)

        self.include = tk.BooleanVar(value=True)
        self.include_button = ttk.Checkbutton(
            fields, text="Write metadata for this photograph",
            variable=self.include, command=self._on_include_toggled,
        )
        self.include_button.pack(anchor="w", pady=(0, 6))
        self.edit_widgets = [self.include_button]

        self.verdict = ttk.Label(fields, text="", wraplength=460, justify="left")
        self.verdict.pack(anchor="w", pady=(0, 10))

        self.choice_vars: Dict[str, tk.BooleanVar] = {}
        for key, label in FIELDS:
            var = tk.BooleanVar(value=DEFAULT_CHOICES[key])
            self.choice_vars[key] = var
            row = ttk.Frame(fields)
            row.pack(fill="x", anchor="w")
            button = ttk.Checkbutton(
                row, text=label, variable=var,
                command=lambda k=key: self._on_choice_toggled(k),
            )
            button.pack(side="left")
            self.edit_widgets.append(button)
            if key == "rating":
                self.rating_var = tk.StringVar(value="0")
                spinbox = ttk.Spinbox(
                    row, from_=0, to=5, width=3, textvariable=self.rating_var,
                    command=self._commit_current,
                )
                spinbox.pack(side="left", padx=6)
                self.edit_widgets.append(spinbox)

        ttk.Label(fields, text="Keywords (comma separated)").pack(anchor="w", pady=(10, 2))
        self.keywords_box = tk.Text(fields, height=3, wrap="word")
        self.keywords_box.pack(fill="x")

        ttk.Label(fields, text="Description").pack(anchor="w", pady=(10, 2))
        self.description_box = tk.Text(fields, height=4, wrap="word")
        self.description_box.pack(fill="both", expand=True)
        self.replace_description = tk.BooleanVar(value=False)
        replace_caption = ttk.Checkbutton(fields, text="Replace the existing caption",
                                          variable=self.replace_description)
        replace_caption.pack(anchor="w")
        self.edit_widgets.extend((self.keywords_box, self.description_box, replace_caption))

    # ------------------------------------------------------------------ list

    def _row_text(self, entry: Entry) -> str:
        if entry.error:
            return f"⚫ {entry.photo.name}"
        if entry.result is None:
            return f"   {entry.photo.name}  ..."
        icon = DECISION_ICONS.get(entry.result.decision, "  ")
        return f"{icon} {entry.result.decision:<7} {entry.photo.name}"

    def _populate_list(self):
        for index, entry in enumerate(self.entries):
            self.tree.insert("", "end", iid=str(index), text=self._row_text(entry), values=("",))
        if self.entries:
            self.tree.selection_set("0")

    def _refresh_row(self, index: int):
        entry = self.entries[index]
        tick = "✓" if entry.ready and entry.choices.get("_include", True) else ""
        self.tree.item(str(index), text=self._row_text(entry), values=(tick,))

    # ------------------------------------------------------------------ analysis feed

    def on_result(self, index: int, result: Optional[CullResult], error: str = ""):
        """Called on the main thread as each photograph finishes."""
        entry = self.entries[index]
        first_result = not entry.finished
        entry.result = result
        entry.error = error
        if first_result:
            self.done_count += 1
            entry.finished = True
            entry.choices.setdefault("_include", entry.ready)

        if first_result and result is not None:
            entry.keywords_text = ", ".join(result.metrics.keywords or [])
            entry.description_text = result.metrics.description or ""
            entry.rating = suggested_rating(result.metrics)

        self._refresh_row(index)
        self.progress["value"] = self.done_count
        self.status.config(text=f"Analysed {self.done_count} of {len(self.entries)}")

        if (first_result and self.current is entry) or (self.current is None and index == 0):
            self._show(entry)

    def on_analysis_finished(self, message: str = "", grouped_results=None):
        self._commit_current()
        if grouped_results is not None:
            for entry, result in zip(self.entries, grouped_results):
                entry.result = result
        self.analysis_done = True
        ready = sum(1 for e in self.entries if e.ready)
        self.status.config(
            text=message or f"Analysed {len(self.entries)} photographs, {ready} ready to write"
        )
        if ready:
            self.write_button.state(["!disabled"])
            self._choose_default_sidecars()
        # Bursts are only grouped once every frame is in, so the keywords for any
        # photograph in a burst change at the end of the run.
        for index in range(len(self.entries)):
            self._refresh_row(index)
        if self.current:
            self._show(self.current)

    def on_analysis_failed(self, message: str, retry_in_fast_mode: Optional[Callable] = None):
        self.analysis_done = True
        self.status.config(text="Analysis failed")

        # Ollama being down is the common failure and it has a useful answer: the
        # measurement-only path needs no model at all. Offering it here saves closing
        # the window, starting Ollama and re-selecting everything in ON1.
        if retry_in_fast_mode is not None and messagebox.askyesno(
            "PhotoCuller",
            f"{message}\n\nRun measurement-only fast mode instead? It can tell sharp "
            "from soft and judge exposure, but it never proposes a deletion and writes "
            "no descriptions or keywords.",
            parent=self.root,
        ):
            self.status.config(text="Retrying in fast mode...")
            self.progress["value"] = 0
            retry_in_fast_mode()
            return

        messagebox.showerror("PhotoCuller", message, parent=self.root)

    def _choose_default_sidecars(self):
        """Tick whichever sidecar this folder already uses."""
        photos = [e.photo for e in self.entries if e.ready]
        has_on1 = any(p.with_suffix(".on1").exists() for p in photos)
        self.write_on1.set(has_on1)
        self.write_xmp.set(not has_on1)

    # ------------------------------------------------------------------ selection

    def _on_select(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        self._commit_current()
        self._show(self.entries[int(selection[0])])

    def _commit_current(self):
        """Copy the widgets back into the entry before we show a different photograph."""
        entry = self.current
        if entry is None or not entry.ready:
            return
        entry.keywords_text = self.keywords_box.get("1.0", "end").strip()
        entry.description_text = self.description_box.get("1.0", "end").strip()
        entry.rating = self.rating_var.get()
        entry.replace_description = self.replace_description.get()
        entry.choices["_include"] = self.include.get()
        for key, var in self.choice_vars.items():
            entry.choices[key] = var.get()

    def _on_choice_toggled(self, key: str):
        if self.current is not None and self.current.ready:
            self.current.choices[key] = self.choice_vars[key].get()

    def _on_include_toggled(self):
        if self.current is not None and self.current.ready:
            self.current.choices["_include"] = self.include.get()
            self._refresh_row(self.entries.index(self.current))

    def _show(self, entry: Entry):
        self.current = entry
        photo = entry.photo

        if entry.error:
            self.headline.config(text=photo.name)
            self.subline.config(text=f"could not be analysed: {entry.error}")
            self.verdict.config(text="")
        elif entry.result is None:
            self.headline.config(text=photo.name)
            self.subline.config(text="analysing...")
            self.verdict.config(text="")
        else:
            result = entry.result
            self.headline.config(
                text=f"{DECISION_ICONS.get(result.decision, '')} {result.decision}"
                     f"  ({result.confidence:.2f})"
            )
            note = entry.resolved.note
            self.subline.config(text=f"{photo.name}" + (f"   -  {note}" if note else ""))
            self.verdict.config(text=self._verdict_text(result))

        self.include.set(entry.choices.get("_include", entry.ready))
        for key, var in self.choice_vars.items():
            var.set(entry.choices.get(key, DEFAULT_CHOICES[key]))
        self.rating_var.set(entry.rating)
        self.replace_description.set(entry.replace_description)

        self.keywords_box.config(state="normal")
        self.description_box.config(state="normal")
        self.keywords_box.delete("1.0", "end")
        self.keywords_box.insert("1.0", entry.keywords_text)
        self.description_box.delete("1.0", "end")
        self.description_box.insert("1.0", entry.description_text)
        for widget in self.edit_widgets:
            widget.config(state="normal" if entry.ready and not self.writing else "disabled")
        self._show_thumbnail(entry)

    def _verdict_text(self, result: CullResult) -> str:
        metrics = result.metrics
        lines = [
            f"sharpness {metrics.subject_sharpness or '-'}    "
            f"exposure {metrics.exposure or '-'}    framing {metrics.framing or '-'}",
        ]
        if metrics.subject:
            lines.append(f"subject: {metrics.subject}")
        if result.issues:
            lines.append("issues: " + ", ".join(result.issues))
        if metrics.verdict_reason:
            lines.append(metrics.verdict_reason)
        if metrics.focus_reason:
            lines.append("Focus: " + metrics.focus_reason)
        if metrics.raw_saturated_fraction is not None:
            lines.append(f"RAW saturated sensor sites: {metrics.raw_saturated_fraction:.2%}")
        if result.tags_pending:
            lines.append("Description and keywords are pending")
        if result.group_size > 1:
            role = "best" if result.is_best_of_group else "alternate"
            lines.append(f"burst: {role} of {result.group_size}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ thumbnails

    def _show_thumbnail(self, entry):
        key = entry.photo
        if key in self.thumbnails:
            image = self.thumbnails[key]
            self.thumbnails.move_to_end(key)
            self.thumbnail_label.config(image=image or "", text="" if image else "(no preview)")
            return
        self.thumbnail_label.config(image="", text="loading preview...", width=40)
        if not self.thumbnail_active and not self.cancelled.is_set():
            self.thumbnail_active = True
            threading.Thread(target=self._load_thumbnail, args=(entry,), daemon=True).start()

    def _load_thumbnail(self, entry):
        try:
            image = self.thumbnail_loader(entry.photo)
            if image is not None:
                image = image.convert("RGB")
                image.thumbnail(THUMBNAIL_SIZE)
        except Exception:
            image = None
        self.post(self._thumbnail_finished, entry, image)

    def _thumbnail_finished(self, entry, image):
        self.thumbnail_active = False
        self.thumbnails[entry.photo] = ImageTk.PhotoImage(image) if image is not None else None
        if len(self.thumbnails) > 12:
            self.thumbnails.popitem(last=False)
        if self.current is not None:
            self._show_thumbnail(self.current)

    # ------------------------------------------------------------------ writing

    def _apply_to_all(self):
        """Copy this photograph's ticks onto every other one, text left alone."""
        self._commit_current()
        if self.current is None or not self.current.ready or self.writing:
            return
        ticks = {key: self.current.choices.get(key, DEFAULT_CHOICES[key]) for key, _ in FIELDS}
        for index, entry in enumerate(self.entries):
            if entry is not self.current and entry.ready:
                entry.choices.update(ticks)
                self._refresh_row(index)
        self.status.config(text="Applied the current ticks to every photograph")

    def _write(self):
        if self.writing:
            return
        self._commit_current()

        styles = []
        if self.write_on1.get():
            styles.append("on1")
        if self.write_xmp.get():
            styles.append("xmp")
        if not styles:
            messagebox.showwarning(
                "PhotoCuller", "Tick .on1, .xmp or both first.", parent=self.root
            )
            return

        chosen = [e for e in self.entries if e.ready and e.choices.get("_include", True)]
        if not chosen:
            messagebox.showwarning(
                "PhotoCuller", "No photographs are ticked for writing.", parent=self.root
            )
            return

        tasks = []
        for entry in chosen:
            try:
                rating = validated_rating(entry.rating) if entry.choices.get("rating") else None
            except ValueError as exc:
                messagebox.showwarning("PhotoCuller", f"{entry.photo.name}: {exc}", parent=self.root)
                return
            options = WriteOptions(
                keywords=entry.choices.get("keywords", True),
                culler_keywords=entry.choices.get("culler_keywords", True),
                description=entry.choices.get("description", True),
                force_description=entry.replace_description,
                analysis=entry.choices.get("analysis", True),
                rating=rating, force_rating=rating is not None,
            )
            tasks.append((self._result_with_edits(entry), options))
        self.writing = True
        self.cancel_writes.clear()
        self.write_button.state(["disabled"])
        self.cancel_button.config(text="Cancel writes")
        if self.current:
            self._show(self.current)
        self.status.config(text="Checking sidecar destinations")
        threading.Thread(target=self._write_worker, args=(styles, tasks), daemon=False).start()

    def _write_worker(self, styles, tasks):
        try:
            written, missing, failed, skipped = publish_selection(
                styles, tasks, lambda: self.cancelled.is_set() or self.cancel_writes.is_set(),
                lambda done, total: self.post(self._write_progress, done, total),
            )
        except Exception as exc:
            written, missing, failed, skipped = 0, [], [str(exc)], 0
        self.post(self._report, written, len(tasks), styles, missing, failed, skipped)

    def _write_progress(self, done, total):
        self.status.config(text=f"Processed {done} of {total} sidecar writes")

    def _result_with_edits(self, entry: Entry) -> CullResult:
        keywords = [k.strip() for k in entry.keywords_text.split(",") if k.strip()]
        metrics = replace(
            entry.result.metrics, keywords=keywords, description=entry.description_text
        )
        return deepcopy(replace(entry.result, metrics=metrics))

    def _report(
        self, written: int, chosen: int, styles: List[str], missing_on1: List[str],
        failed: List[str], skipped: int = 0,
    ):
        lines = [f"Wrote {written} sidecar(s) for {chosen} photograph(s) ({', '.join(styles)})."]
        self.writing = False
        self.write_button.state(["!disabled"])
        self.cancel_button.config(text="Cancel")
        if self.current:
            self._show(self.current)
        if skipped:
            lines.append(f"{skipped} sidecar writes cancelled before starting.")
        if missing_on1:
            lines.append(
                f"\n{len(missing_on1)} photograph(s) had no .on1 file yet. ON1 has to have "
                "browsed a photo before its sidecar can be updated:\n  "
                + "\n  ".join(missing_on1[:8])
            )
        if failed:
            lines.append("\nFailed:\n  " + "\n  ".join(failed[:8]))
        if written and "on1" in styles:
            lines.append("\nRestart ON1 to see the keywords in the catalogue.")

        self.status.config(text=lines[0])
        if failed:
            messagebox.showerror("PhotoCuller", "\n".join(lines), parent=self.root)
        else:
            messagebox.showinfo("PhotoCuller", "\n".join(lines), parent=self.root)
            if not skipped and not missing_on1:
                self.close()
