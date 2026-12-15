from __future__ import annotations

ACTIVITY_REGISTRY: dict = {}


def register_activity(cls):
    ACTIVITY_REGISTRY[cls.type_id] = cls
    return cls


def get_activity(type_id: str):
    if type_id not in ACTIVITY_REGISTRY:
        from . import load_all
        load_all()
    return ACTIVITY_REGISTRY[type_id]
