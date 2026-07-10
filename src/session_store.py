"""
Persistent conversation session store backed by SQLite.

Replaces the in-memory ``_sessions`` dict in ``api/routes.py`` with a
durable store that survives API restarts.
"""

import json
import logging
import sqlite3
from pathlib import Path
from contextlib import contextmanager

from langchain_core.messages import AIMessage, HumanMessage

logger = logging.getLogger(__name__)


class SQLiteSessionStore:
    """Persistent session store using SQLite.
    
    Stores conversation history as serialized JSON messages in a
    local SQLite database. Thread-safe via per-call connections.
    
    Example::
    
        store = SQLiteSessionStore("./data/sessions.db")
        history = store.get_history("session-123")
        store.append("session-123", HumanMessage(content="Hello"))
    """

    def __init__(self, db_path: str = "./data/sessions.db") -> None:
        """Initialize the session store.
        
        Args:
            db_path: Path to the SQLite database file.
                     Parent directories are created automatically.
        """
        self._db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        logger.info("SQLiteSessionStore initialized at %s", db_path)

    def _init_db(self) -> None:
        """Create the messages table if it doesn't exist."""
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_session_id
                ON messages(session_id)
            """)
            conn.commit()

    @contextmanager
    def _connect(self):
        """Yield a SQLite connection with auto-close."""
        conn = sqlite3.connect(self._db_path)
        try:
            yield conn
        finally:
            conn.close()

    def get_history(
        self, session_id: str
    ) -> list[HumanMessage | AIMessage]:
        """Retrieve the full conversation history for a session.
        
        Args:
            session_id: Unique session identifier.
        
        Returns:
            Ordered list of HumanMessage and AIMessage objects.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
                (session_id,),
            )
            messages = []
            for role, content in cursor.fetchall():
                if role == "human":
                    messages.append(HumanMessage(content=content))
                elif role == "ai":
                    messages.append(AIMessage(content=content))
            return messages

    def append(
        self,
        session_id: str,
        message: HumanMessage | AIMessage,
    ) -> None:
        """Append a message to a session's history.
        
        Args:
            session_id: Unique session identifier.
            message: A HumanMessage or AIMessage to persist.
        """
        role = "human" if isinstance(message, HumanMessage) else "ai"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, message.content),
            )
            conn.commit()

    def delete_session(self, session_id: str) -> bool:
        """Delete all messages for a session.
        
        Args:
            session_id: Session to delete.
        
        Returns:
            True if messages were deleted, False if session didn't exist.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE session_id = ?",
                (session_id,),
            )
            conn.commit()
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info("Deleted session '%s'", session_id)
            return deleted

    def list_sessions(self) -> list[str]:
        """Return all unique session IDs.
        
        Returns:
            List of session ID strings.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT DISTINCT session_id FROM messages ORDER BY session_id"
            )
            return [row[0] for row in cursor.fetchall()]
