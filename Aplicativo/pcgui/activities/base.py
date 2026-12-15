"""Activity base class.

  type_id      unique string stored in project files
  title        default node title
  Params       pydantic model with the node parameters (JSON-serialisable)
  accepts      type_ids of allowed parents (empty tuple = may sit at the project root)
  computes     True if run() produces a Result in the worker process (calculators); False for renderers
  run(params, context, progress, cancelled, log) -> Result     executed in the worker process, Qt-free
  context      dict with the params of the ancestors, keyed by their type_id (e.g. context['system'])
"""
from __future__ import annotations

from typing import Callable, ClassVar

from pydantic import BaseModel


class Activity:
    type_id: ClassVar[str] = ""
    title: ClassVar[str] = ""
    Params: ClassVar[type[BaseModel]] = BaseModel
    accepts: ClassVar[tuple] = ()
    computes: ClassVar[bool] = False
    renderer: ClassVar[str | None] = None        # 'plot' | 'table' | None: which result pane draws this node
    result_kinds: ClassVar[tuple] = ()           # renderers: Result.kind values they can draw (empty = any)

    @classmethod
    def default_params(cls) -> dict:
        return cls.Params().model_dump()

    @classmethod
    def draw(cls, fig, result, params: dict):
        """Plot renderers: draw `result` on the matplotlib Figure `fig` (GUI thread, Qt-free)."""
        raise NotImplementedError

    @classmethod
    def blocks(cls, result, params: dict) -> list:
        """Table renderers: -> list of (title, headers, rows)."""
        raise NotImplementedError

    @classmethod
    def run(cls, params: dict, context: dict, progress: Callable[[float, str], None],
            cancelled: Callable[[], bool], log: Callable[[str], None]):
        raise NotImplementedError
