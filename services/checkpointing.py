"""Shared LangGraph persistence: one MongoDB checkpointer for every workflow.

One conversation = one ``thread_id`` (``conversations.thread_id``), shared by every
workflow that runs inside it. Each workflow keeps its own checkpoint history under
its own ``checkpoint_ns`` (``workflow:<name>``) inside that thread, so the input
pipeline and the hotel graph never read or overwrite each other's state.

Why an adapter instead of passing ``checkpoint_ns`` in the run config: LangGraph treats
a non-empty namespace on a root graph as a *subgraph* lookup, so ``graph.get_state``
fails with "Subgraph ... not found". The graphs therefore keep running at the root
namespace ``""`` and :class:`NamespacedCheckpointSaver` maps it to the workflow's
namespace on the way into MongoDB (and back on the way out).

Usage::

    graph = build_hotel_graph(checkpointer=workflow_checkpointer("hotel"))
    graph.invoke(state, thread_config(conversation.thread_id))

Lifecycle: the MongoDB client is the one opened by ``services.database.init_chat_db``
(one pool per process); the ``MongoDBSaver`` and each workflow's adapter are created
once per process and reused across Streamlit reruns. The client is closed at exit.
"""
from __future__ import annotations

import atexit
import logging
import re
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)

from config import settings

log = logging.getLogger(__name__)

NS_PREFIX = "workflow:"
_NS_SEP = "|"                       # LangGraph's separator for nested namespaces
_WORKFLOW_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_MAX_THREAD_ID_LEN = 200


class CheckpointerUnavailable(RuntimeError):
    """MongoDB checkpoint storage could not be initialised."""


class InvalidThreadId(ValueError):
    """A thread id is missing or malformed."""


class CheckpointNotFound(LookupError):
    """No saved workflow state exists for this thread."""


# ── Thread ids ────────────────────────────────────────────────────────────────

def require_thread_id(thread_id: Any) -> str:
    """Return the thread id stripped, or raise InvalidThreadId."""
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise InvalidThreadId(f"A non-empty thread id is required, got {thread_id!r}.")
    thread_id = thread_id.strip()
    if len(thread_id) > _MAX_THREAD_ID_LEN or _NS_SEP in thread_id:
        raise InvalidThreadId(f"Invalid thread id {thread_id!r}.")
    return thread_id


def thread_config(thread_id: str) -> RunnableConfig:
    """Run config for a conversation's shared thread (root namespace; see module doc)."""
    return {"configurable": {"thread_id": require_thread_id(thread_id)}}


# ── Namespace adapter ─────────────────────────────────────────────────────────

def workflow_namespace(name: str) -> str:
    if not _WORKFLOW_NAME.match(name or ""):
        raise ValueError(f"Invalid workflow name {name!r} (use lowercase letters, digits, _).")
    return NS_PREFIX + name


class NamespacedCheckpointSaver(BaseCheckpointSaver):
    """View of another saver in which the graph's namespaces live under ``namespace``.

    Graph side ``""`` <-> stored ``namespace``; graph side ``"sub:1"`` (a subgraph) <->
    stored ``namespace|sub:1``. Everything else is delegated unchanged.
    """

    def __init__(self, inner: BaseCheckpointSaver, namespace: str):
        super().__init__(serde=inner.serde)
        self.inner = inner
        self.namespace = namespace

    # namespace translation
    def _ns_in(self, ns: str) -> str:
        return self.namespace if not ns else f"{self.namespace}{_NS_SEP}{ns}"

    def _ns_out(self, ns: str) -> Optional[str]:
        """Graph-side namespace for a stored one, or None if it isn't ours."""
        if ns == self.namespace:
            return ""
        prefix = self.namespace + _NS_SEP
        return ns[len(prefix):] if ns.startswith(prefix) else None

    def _config_in(self, config: Optional[RunnableConfig]) -> Optional[RunnableConfig]:
        if config is None:
            return None
        conf = dict(config.get("configurable") or {})
        conf["checkpoint_ns"] = self._ns_in(conf.get("checkpoint_ns", ""))
        return {**config, "configurable": conf}

    def _config_out(self, config: Optional[RunnableConfig]) -> Optional[RunnableConfig]:
        if config is None:
            return None
        conf = dict(config.get("configurable") or {})
        if "checkpoint_ns" in conf:
            out = self._ns_out(conf["checkpoint_ns"])
            conf["checkpoint_ns"] = out if out is not None else conf["checkpoint_ns"]
        return {**config, "configurable": conf}

    def _tuple_out(self, tup: Optional[CheckpointTuple]) -> Optional[CheckpointTuple]:
        if tup is None:
            return None
        return tup._replace(config=self._config_out(tup.config),
                            parent_config=self._config_out(tup.parent_config))

    def _ours(self, tup: CheckpointTuple) -> bool:
        return self._ns_out(tup.config["configurable"].get("checkpoint_ns", "")) is not None

    def _list_args(self, config: Optional[RunnableConfig]):
        """Inner list() config; without a namespace, list the thread and filter ours."""
        if config is not None and "checkpoint_ns" in (config.get("configurable") or {}):
            return self._config_in(config), False
        return config, True

    # sync API
    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return self._tuple_out(self.inner.get_tuple(self._config_in(config)))

    def list(self, config: Optional[RunnableConfig], *, filter: Optional[dict[str, Any]] = None,
             before: Optional[RunnableConfig] = None,
             limit: Optional[int] = None) -> Iterator[CheckpointTuple]:
        inner_config, must_filter = self._list_args(config)
        found = 0
        for tup in self.inner.list(inner_config, filter=filter, before=self._config_in(before),
                                   limit=None if must_filter else limit):
            if must_filter and not self._ours(tup):
                continue
            yield self._tuple_out(tup)
            found += 1
            if limit is not None and found >= limit:
                return

    def put(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata,
            new_versions: ChannelVersions) -> RunnableConfig:
        return self._config_out(self.inner.put(self._config_in(config), checkpoint, metadata,
                                               new_versions))

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str,
                   task_path: str = "") -> None:
        self.inner.put_writes(self._config_in(config), writes, task_id, task_path)

    def delete_thread(self, thread_id: str) -> None:
        """Deletes the whole conversation thread (every workflow's checkpoints)."""
        self.inner.delete_thread(thread_id)

    def get_next_version(self, current, channel):
        return self.inner.get_next_version(current, channel)

    # async API (delegated the same way)
    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return self._tuple_out(await self.inner.aget_tuple(self._config_in(config)))

    async def alist(self, config: Optional[RunnableConfig], *,
                    filter: Optional[dict[str, Any]] = None,
                    before: Optional[RunnableConfig] = None,
                    limit: Optional[int] = None) -> AsyncIterator[CheckpointTuple]:
        inner_config, must_filter = self._list_args(config)
        found = 0
        async for tup in self.inner.alist(inner_config, filter=filter,
                                          before=self._config_in(before),
                                          limit=None if must_filter else limit):
            if must_filter and not self._ours(tup):
                continue
            yield self._tuple_out(tup)
            found += 1
            if limit is not None and found >= limit:
                return

    async def aput(self, config: RunnableConfig, checkpoint: Checkpoint,
                   metadata: CheckpointMetadata, new_versions: ChannelVersions) -> RunnableConfig:
        return self._config_out(await self.inner.aput(self._config_in(config), checkpoint,
                                                      metadata, new_versions))

    async def aput_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]],
                          task_id: str, task_path: str = "") -> None:
        await self.inner.aput_writes(self._config_in(config), writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await self.inner.adelete_thread(thread_id)


# ── Process-wide MongoDB saver ────────────────────────────────────────────────

_lock = threading.Lock()
_base_saver: Optional[BaseCheckpointSaver] = None
_workflow_savers: dict[str, NamespacedCheckpointSaver] = {}


def _create_mongo_saver() -> BaseCheckpointSaver:
    from langgraph.checkpoint.mongodb import MongoDBSaver

    from services.database import init_chat_db

    db = init_chat_db()
    if db is None:
        raise CheckpointerUnavailable(
            "MongoDB is not configured or not reachable, so conversation state can't be "
            "saved. Check MONGODB_URI in .env and restart the app.")
    try:
        # MongoDBSaver creates its own collections and indexes in the app database.
        saver = MongoDBSaver(
            db.client, db_name=db.name,
            checkpoint_collection_name=settings.CHECKPOINT_COLLECTION,
            writes_collection_name=settings.CHECKPOINT_WRITES_COLLECTION,
        )
    except Exception as exc:
        log.exception("Could not initialise the MongoDB checkpointer.")
        raise CheckpointerUnavailable(f"Could not initialise MongoDB checkpoints: {exc}") from exc
    atexit.register(_shutdown, saver)
    log.info("LangGraph checkpoints stored in MongoDB %s.%s / %s", db.name,
             settings.CHECKPOINT_COLLECTION, settings.CHECKPOINT_WRITES_COLLECTION)
    return saver


def _shutdown(saver) -> None:
    try:
        saver.close()
    except Exception:          # already closed / interpreter shutting down
        pass


def get_base_saver() -> BaseCheckpointSaver:
    """The process-wide MongoDB saver (created on first use)."""
    global _base_saver
    with _lock:
        if _base_saver is None:
            _base_saver = _create_mongo_saver()
        return _base_saver


def workflow_checkpointer(name: str) -> NamespacedCheckpointSaver:
    """Checkpointer for one workflow (``workflow:<name>`` namespace); one per process.

    New workflows (flight, itinerary, transport, ...) call this with their own name.
    """
    namespace = workflow_namespace(name)
    with _lock:
        saver = _workflow_savers.get(name)
    if saver is None:
        base = get_base_saver()
        with _lock:
            saver = _workflow_savers.setdefault(name, NamespacedCheckpointSaver(base, namespace))
    return saver


def reset_for_tests(base: Optional[BaseCheckpointSaver] = None) -> None:
    """Drop cached savers; optionally install ``base`` (e.g. an InMemorySaver)."""
    global _base_saver
    with _lock:
        _base_saver = base
        _workflow_savers.clear()
