"""Two profile stores can hold the same session id after a restore (#160525): a turn running in
one profile's scope must read and write that profile's store, not the first matching route's."""

from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig
from gateway.session import SessionEntry, SessionStore
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session

SESSION_ID = "20261126_120000_shared01"
KEYS = {"alpha": "agent:alpha:webapp:dm:1", "beta": "agent:beta:webapp:dm:1"}


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    for name in KEYS:
        home = root / "profiles" / name
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=root / "sessions", config=GatewayConfig(multiplex_profiles=True))
    store._loaded = True
    store.root = root
    for name, key in KEYS.items():
        db = store._persistence_for_key(key)
        seed_session(db, SESSION_ID, "webapp")
        seed_messages(db, SESSION_ID, {"role": "user", "content": f"marker-{name}"})
    return store


def _publish(store, order):
    now = datetime.now(UTC)
    for name in order:
        store._entries[KEYS[name]] = SessionEntry(
            session_key=KEYS[name], session_id=SESSION_ID, created_at=now, updated_at=now)


@pytest.mark.parametrize("order", [("alpha", "beta"), ("beta", "alpha")])
def test_scoped_turn_reads_and_writes_its_own_profiles_store(store, order):
    _publish(store, order)
    for name, key in KEYS.items():
        token = set_hermes_home_override(str(store.root / "profiles" / name))
        try:
            assert [m["content"] for m in store.load_transcript(SESSION_ID)] == [f"marker-{name}"]
            store.append_to_transcript(SESSION_ID, {"role": "assistant", "content": f"reply-{name}"})
        finally:
            reset_hermes_home_override(token)
    for name, key in KEYS.items():
        rows = transcript_rows(store._persistence_for_key(key), SESSION_ID)
        assert [r["content"] for r in rows] == [f"marker-{name}", f"reply-{name}"]


def test_unscoped_work_keeps_the_first_route(store):
    _publish(store, ("beta", "alpha"))
    assert store._owner_key_for_session_id(SESSION_ID) == KEYS["beta"]
