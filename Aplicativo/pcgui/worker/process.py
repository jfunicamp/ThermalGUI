"""Worker process main loop and message protocol (Qt-free).

GUI -> worker (in_q):  ('job', job_id, type_id, params, context) | None (quit)
worker -> GUI (out_q): ('progress', job_id, fraction, text) | ('log', job_id, text) | ('done', job_id, pickled Result)
                       | ('cancelled', job_id) | ('error', job_id, traceback_text) | ('ready', None)
Soft cancel: the shared Event is checked between chunks; hard cancel = terminate the process and start a new one.
"""
from __future__ import annotations

import os
import pickle
import traceback


def worker_main(in_q, out_q, cancel_evt):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    from ..activities import get_activity, load_all
    from ..core.calc import Cancelled
    load_all()
    out_q.put(("ready", None))
    while True:
        msg = in_q.get()
        if msg is None:
            break
        _, job_id, type_id, params, context = msg
        # the GUI clears cancel_evt BEFORE submitting, so a cancel requested while the job waits is not lost
        try:
            if cancel_evt.is_set():
                raise Cancelled()
            act = get_activity(type_id)
            res = act.run(params, context,
                          progress=lambda f, s, j=job_id: out_q.put(("progress", j, float(f), str(s))),
                          cancelled=cancel_evt.is_set,
                          log=lambda s, j=job_id: out_q.put(("log", j, str(s))))
            if cancel_evt.is_set():
                raise Cancelled()
            out_q.put(("done", job_id, pickle.dumps(res)))
        except Cancelled:
            out_q.put(("cancelled", job_id))
        except Exception:
            out_q.put(("error", job_id, traceback.format_exc()))
