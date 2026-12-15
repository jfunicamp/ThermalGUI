"""Project model: a tree of activity nodes + cached results. Saved as a folder 'name.pcproj/' with project.json and
results/<node_id>.nc. Results are a disposable cache: each one stores the key (params of the node and its ancestors + the
content fingerprint of the database file) it was computed with; it is fresh only while that key is unchanged."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict, dataclass, field

from .result import Result
from .system import file_fingerprint

SCHEMA_VERSION = 1


@dataclass
class Node:
    id: str
    type_id: str
    title: str
    parent_id: str | None
    params: dict = field(default_factory=dict)

    def params_hash(self) -> str:
        return hashlib.sha1(json.dumps(self.params, sort_keys=True, default=str).encode()).hexdigest()[:12]


@dataclass
class Project:
    name: str = "Untitled"
    nodes: dict = field(default_factory=dict)        # id -> Node (insertion order = display order)
    results: dict = field(default_factory=dict)      # node id -> Result
    result_keys: dict = field(default_factory=dict)  # node id -> key the result was computed with
    result_tokens: dict = field(default_factory=dict)  # node id -> file identity of the result object
    path: str | None = None
    load_warnings: list = field(default_factory=list)

    # --- tree ---------------------------------------------------------------------------------------------------
    def add(self, type_id: str, title: str, parent_id: str | None, params: dict) -> Node:
        n = Node(uuid.uuid4().hex[:8], type_id, title, parent_id, params)
        self.nodes[n.id] = n
        return n

    def children(self, node_id: str | None) -> list[Node]:
        return [n for n in self.nodes.values() if n.parent_id == node_id]

    def ancestors(self, node_id: str) -> list[Node]:
        out, n = [], self.nodes[node_id]
        while n.parent_id is not None:
            n = self.nodes[n.parent_id]; out.append(n)
        return out

    def remove(self, node_id: str) -> None:
        for c in self.children(node_id):
            self.remove(c.id)
        self.nodes.pop(node_id, None); self.results.pop(node_id, None); self.result_keys.pop(node_id, None)
        self.result_tokens.pop(node_id, None)

    def context(self, node_id: str) -> dict:
        """Params of the ancestors keyed by type_id (nearest ancestor wins)."""
        ctx = {}
        for a in reversed(self.ancestors(node_id)):
            ctx[a.type_id] = a.params
        return ctx

    def lineage_key(self, node_id: str) -> str:
        chain = [self.nodes[node_id]] + self.ancestors(node_id)
        parts = [n.params_hash() for n in chain]
        for n in chain:                       # database content, not only its path
            tdb = n.params.get("tdb_path") if isinstance(n.params, dict) else None
            if tdb:
                parts.append(file_fingerprint(tdb).split("|", 1)[-1])
        return "-".join(parts)

    def is_fresh(self, node_id: str) -> bool:
        return node_id in self.results and node_id in self.nodes and self.result_keys.get(node_id) == self.lineage_key(node_id)

    def set_result(self, node_id: str, result: Result, key: str) -> None:
        """key: the lineage key captured when the calculation was SUBMITTED."""
        self.results[node_id] = result
        self.result_keys[node_id] = key
        self.result_tokens[node_id] = uuid.uuid4().hex      # new file identity: never reuse an older file

    # --- persistence ---------------------------------------------------------------------------------------------
    def save(self, path: str) -> None:
        """Results first (new files), then the manifest atomically; stale result files are removed last."""
        if not path.endswith(".pcproj"):
            path += ".pcproj"
        rdir = os.path.join(path, "results")
        os.makedirs(rdir, exist_ok=True)
        files = {}
        for nid, res in self.results.items():
            tok = self.result_tokens.setdefault(nid, uuid.uuid4().hex)
            fn = f"{nid}-{tok}.nc"
            full = os.path.join(rdir, fn)
            if not os.path.exists(full):
                res.meta["pcgui_key"] = self.result_keys.get(nid, "")
                tmp = full + ".tmp"
                res.to_netcdf(tmp)
                os.replace(tmp, full)
            files[nid] = fn
        data = {"schema_version": SCHEMA_VERSION, "name": self.name,
                "nodes": [asdict(n) for n in self.nodes.values()], "result_keys": self.result_keys, "result_files": files}
        tmp = os.path.join(path, "project.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, os.path.join(path, "project.json"))
        keep = set(files.values())
        for fn in os.listdir(rdir):
            if fn not in keep:
                try:
                    os.remove(os.path.join(rdir, fn))
                except OSError:
                    pass
        self.path = path

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(os.path.join(path, "project.json"), encoding="utf-8") as f:
            data = json.load(f)
        ver = data.get("schema_version", 0)
        if ver > SCHEMA_VERSION:
            raise ValueError(f"project schema version {ver} is newer than this program ({SCHEMA_VERSION})")
        p = cls(name=data.get("name", "Untitled"), path=path)
        for nd in data["nodes"]:
            n = Node(**nd); p.nodes[n.id] = n
        rdir = os.path.join(path, "results")
        for nid, fn in data.get("result_files", {}).items():
            if nid not in p.nodes:
                continue
            try:
                res = Result.from_netcdf(os.path.join(rdir, fn))
                key = data.get("result_keys", {}).get(nid, "")
                if not key or res.meta.get("pcgui_key") != key:
                    raise ValueError("the file cannot be verified as this calculation's result (missing or different "
                                     "embedded key)")
                p.results[nid] = res
                p.result_keys[nid] = key
                p.result_tokens[nid] = fn[len(nid) + 1:-3] if fn.startswith(nid + "-") else uuid.uuid4().hex
            except Exception as e:           # a damaged cache must not prevent opening the project
                p.load_warnings.append(f"result of '{p.nodes[nid].title}' could not be read ({e}); it will be recalculated")
        return p

    @staticmethod
    def delete(path: str) -> None:
        shutil.rmtree(path, ignore_errors=True)
