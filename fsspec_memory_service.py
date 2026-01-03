import json
import re
import asyncio
import time
from typing import TYPE_CHECKING
from datetime import datetime
from typing_extensions import override
import fsspec

from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.memory import _utils

if TYPE_CHECKING:
    from google.adk.events.event import Event
    from google.adk.sessions.session import Session


def _extract_words_lower(text: str) -> set[str]:
    """Extracts words from a string and converts them to lowercase."""
    return set([word.lower() for word in re.findall(r'[A-Za-z]+', text)])


class FsspecMemoryService(BaseMemoryService):
    """A persistent memory service using fsspec for storage.
    
    Uses keyword matching like InMemoryMemoryService but persists data to filesystem
    or cloud storage via fsspec.
    
    Storage structure:
        {base_path}/{app_name}/{user_id}/sessions.json
    
    Features:
        - TTL-based cleanup: Removes sessions older than ttl_days
        - Session limit: Keeps only the most recent max_sessions per user
        - Lazy deletion: Cleanup happens on read/write operations
    
    Args:
        base_path: Base path for storage (default: "./memory_data")
                   Can be local path or cloud storage (gs://, s3://, etc.)
        ttl_days: Number of days to keep sessions (default: 30)
        max_sessions_per_user: Maximum number of sessions to keep per user (default: 100)
        **storage_options: Additional options for fsspec filesystem
    """

    def __init__(
        self, 
        base_path: str = "./memory_data",
        ttl_days: int = 30,
        max_sessions_per_user: int = 100,
        **storage_options
    ):
        self.base_path = base_path.rstrip("/")
        self.ttl_days = ttl_days
        self.max_sessions_per_user = max_sessions_per_user
        self.storage_options = storage_options
        self._fs = None
        self._lock = asyncio.Lock()

    def _get_fs(self):
        """Lazy initialization of fsspec filesystem."""
        if self._fs is None:
            self._fs = fsspec.filesystem(
                fsspec.utils.get_protocol(self.base_path),
                **self.storage_options
            )
        return self._fs

    def _get_user_path(self, app_name: str, user_id: str) -> str:
        """Get the storage path for a specific user."""
        return f"{self.base_path}/{app_name}/{user_id}/sessions.json"

    def _cleanup_sessions(self, sessions_data: dict) -> dict:
        """Remove old sessions based on TTL and session limit.
        
        Args:
            sessions_data: Dictionary of session_id -> events list
            
        Returns:
            Cleaned dictionary with only valid sessions
        """
        if not sessions_data:
            return sessions_data
        
        cutoff_timestamp = time.time() - (self.ttl_days * 24 * 3600)
        
        # Filter by TTL: keep only sessions with recent events
        valid_sessions = {}
        for session_id, events in sessions_data.items():
            if not events:
                continue
            
            # Check timestamp of last event
            last_event_timestamp = events[-1].get("timestamp", 0)
            if last_event_timestamp > cutoff_timestamp:
                valid_sessions[session_id] = events
        
        # Limit number of sessions: keep only the most recent ones
        if len(valid_sessions) > self.max_sessions_per_user:
            # Sort by last event timestamp (most recent first)
            sorted_sessions = sorted(
                valid_sessions.items(),
                key=lambda x: x[1][-1].get("timestamp", 0) if x[1] else 0,
                reverse=True
            )
            # Keep only the most recent max_sessions_per_user
            valid_sessions = dict(sorted_sessions[:self.max_sessions_per_user])
        
        return valid_sessions

    async def _load_user_sessions(self, app_name: str, user_id: str) -> dict:
        """Load sessions data for a user from storage."""
        path = self._get_user_path(app_name, user_id)
        fs = self._get_fs()
        
        try:
            if fs.exists(path):
                with fs.open(path, 'r') as f:
                    sessions_data = json.load(f)
                    # Apply cleanup when loading
                    return self._cleanup_sessions(sessions_data)
        except Exception:
            pass
        
        return {}

    async def _save_user_sessions(self, app_name: str, user_id: str, sessions_data: dict):
        """Save sessions data for a user to storage."""
        path = self._get_user_path(app_name, user_id)
        fs = self._get_fs()
        
        fs.makedirs(f"{self.base_path}/{app_name}/{user_id}", exist_ok=True)
        
        with fs.open(path, 'w') as f:
            json.dump(sessions_data, f, indent=2, default=self._json_serializer)

    @staticmethod
    def _json_serializer(obj):
        """Custom JSON serializer for objects not serializable by default."""
        if hasattr(obj, 'model_dump'):
            return obj.model_dump()
        if hasattr(obj, '__dict__'):
            return obj.__dict__
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    @staticmethod
    def _event_to_dict(event: "Event") -> dict:
        """Convert an Event object to a dictionary for JSON serialization."""
        return {
            "content": event.content.model_dump() if event.content else None,
            "author": event.author,
            "timestamp": event.timestamp,
        }

    @staticmethod
    def _dict_to_memory_entry(event_dict: dict) -> MemoryEntry:
        """Convert a dictionary back to a MemoryEntry."""
        from google.genai import types
        
        content = None
        if event_dict.get("content"):
            content = types.Content(**event_dict["content"])
        
        return MemoryEntry(
            content=content,
            author=event_dict.get("author"),
            timestamp=_utils.format_timestamp(event_dict.get("timestamp", 0))
            if event_dict.get("timestamp") else None
        )

    @override
    async def add_session_to_memory(self, session: "Session"):
        """Adds a session to the memory service with persistence.
        
        Applies TTL and session limit cleanup automatically.
        """
        async with self._lock:
            sessions_data = await self._load_user_sessions(session.app_name, session.user_id)
            
            events_data = [
                self._event_to_dict(event)
                for event in session.events
                if event.content and event.content.parts
            ]
            
            sessions_data[session.id] = events_data
            
            # Cleanup is applied in _load_user_sessions, but apply again to enforce limits
            sessions_data = self._cleanup_sessions(sessions_data)
            
            await self._save_user_sessions(session.app_name, session.user_id, sessions_data)

    @override
    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
        """Searches for sessions that match the query using keyword matching."""
        async with self._lock:
            sessions_data = await self._load_user_sessions(app_name, user_id)

        words_in_query = _extract_words_lower(query)
        response = SearchMemoryResponse()

        for session_events in sessions_data.values():
            for event_dict in session_events:
                if not event_dict.get("content") or not event_dict["content"].get("parts"):
                    continue
                
                words_in_event = _extract_words_lower(
                    ' '.join([
                        part.get("text", "") 
                        for part in event_dict["content"]["parts"] 
                        if part.get("text")
                    ])
                )
                
                if not words_in_event:
                    continue

                if any(query_word in words_in_event for query_word in words_in_query):
                    response.memories.append(self._dict_to_memory_entry(event_dict))

        return response

