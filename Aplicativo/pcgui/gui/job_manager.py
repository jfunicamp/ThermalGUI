"""Runs activities in the persistent worker process and turns its queue messages into Qt signals."""
from __future__ import annotations

import multiprocessing as mp
import pickle
import queue
import uuid

from PySide6.QtCore import QObject, QTimer, Signal

from ..worker.process import worker_main

HARD_CANCEL_AFTER_MS = 5000


class JobManager(QObject):
    progress = Signal(str, float, str)      # job_id, fraction, text
    log = Signal(str, str)                  # job_id, text
    finished = Signal(str, object)          # job_id, Result
    failed = Signal(str, str)               # job_id, traceback
    cancelled = Signal(str)
    worker_ready = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ctx = mp.get_context("spawn")
        self.current: str | None = None
        self._cancel_requested: set = set()
        self._zombies: list = []
        self._shut = False
        self._start()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._timer.start(100)

    def _start(self):
        self.in_q = self._ctx.Queue()
        self.out_q = self._ctx.Queue()
        self.cancel_evt = self._ctx.Event()
        self.proc = self._ctx.Process(target=worker_main, args=(self.in_q, self.out_q, self.cancel_evt), daemon=True)
        self.proc.start()

    def _dispose(self):
        """Retire the current worker generation: close its queues, terminate it, reap it later (non-blocking)."""
        for q in (self.in_q, self.out_q):
            try:
                q.cancel_join_thread(); q.close()
            except Exception:
                pass
        if self.proc.is_alive():
            self.proc.terminate()
        self._zombies.append(self.proc)

    def _reap(self):
        self._zombies = [p for p in self._zombies if (p.join(0) or p.is_alive())]

    def busy(self) -> bool:
        return self.current is not None

    def submit(self, type_id: str, params: dict, context: dict) -> str:
        if self._shut:
            raise RuntimeError("the calculation process was shut down")
        if self.busy():
            raise RuntimeError("a calculation is already running")
        if not self.proc.is_alive():
            self._dispose(); self._start()
        job_id = uuid.uuid4().hex[:8]
        self.current = job_id
        self.cancel_evt.clear()
        self.in_q.put(("job", job_id, type_id, params, context))
        return job_id

    def cancel(self):
        if not self.busy():
            return
        job_id = self.current
        self._cancel_requested.add(job_id)
        self.cancel_evt.set()
        QTimer.singleShot(HARD_CANCEL_AFTER_MS, lambda: self._hard_cancel(job_id))

    def _hard_cancel(self, job_id):
        if self._shut or self.current != job_id:
            return
        self.log.emit(job_id, "soft cancel did not respond: restarting the calculation process (model caches are lost)")
        self._dispose()
        self._start()
        self.current = None
        self.cancelled.emit(job_id)

    def _poll(self):
        while True:
            try:
                msg = self.out_q.get_nowait()
            except queue.Empty:
                break
            except (EOFError, OSError):
                break
            kind, job_id = msg[0], msg[1]
            if kind == "ready":
                self.worker_ready.emit()
            elif kind == "progress":
                self.progress.emit(job_id, msg[2], msg[3])
            elif kind == "log":
                self.log.emit(job_id, msg[2])
            elif kind == "done":
                self.current = None if self.current == job_id else self.current
                if job_id in self._cancel_requested:      # cancelled after the worker finished: honour the cancel
                    self._cancel_requested.discard(job_id); self.cancelled.emit(job_id)
                else:
                    self.finished.emit(job_id, pickle.loads(msg[2]))
            elif kind == "cancelled":
                self.current = None if self.current == job_id else self.current
                self._cancel_requested.discard(job_id)
                self.cancelled.emit(job_id)
            elif kind == "error":
                self.current = None if self.current == job_id else self.current
                self.failed.emit(job_id, msg[2])
        if self.current is not None and not self.proc.is_alive() and not self._shut:
            job_id, self.current = self.current, None
            self.failed.emit(job_id, "the calculation process died (out of memory?)")
            self._dispose(); self._start()
        self._reap()

    def shutdown(self):
        if self._shut:
            return
        self._shut = True
        self.current = None
        self._timer.stop()
        try:
            self.in_q.put(None)
            self.proc.join(0.3)          # brief grace period at exit; then terminate without waiting
        finally:
            if self.proc.is_alive():
                self.proc.terminate()
            for q in (self.in_q, self.out_q):
                q.cancel_join_thread(); q.close()
