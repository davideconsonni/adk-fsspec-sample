import json
import asyncio
import time
import uuid
from typing import TYPE_CHECKING, Optional, Dict, Any
from datetime import datetime
from typing_extensions import override
import fsspec

from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.base_session_service import ListSessionsResponse
from google.adk.sessions.session import Session
from google.adk.events.event import Event

if TYPE_CHECKING:
    pass


class FsspecSessionService(BaseSessionService):
    """A persistent session service using fsspec for storage.
    
    Stores session data to filesystem or cloud storage via fsspec,
    similar to how FsspecMemoryService works for memory data.
    
    Storage structure:
        {base_path}/{app_name}/{user_id}/{session_id}/session.json
    
    Features:
        - TTL-based cleanup: Removes sessions older than ttl_days
        - Session limit: Keeps only the most recent max_sessions per user
        - Lazy deletion: Cleanup happens on read/write operations
    
    Args:
        base_path: Base path for storage (default: "./session_data")
                   Can be local path or cloud storage (gs://, s3://, etc.)
        ttl_days: Number of days to keep sessions (default: 30)
        max_sessions_per_user: Maximum number of sessions to keep per user (default: 100)
        **storage_options: Additional options for fsspec filesystem
    """

    def __init__(
        self, 
        base_path: str = "./session_data",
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

    def _get_session_path(self, app_name: str, user_id: str, session_id: str) -> str:
        """Get the storage path for a specific session."""
        return f"{self.base_path}/{app_name}/{user_id}/{session_id}/session.json"

    def _get_user_dir(self, app_name: str, user_id: str) -> str:
        """Get the directory path for a user's sessions."""
        return f"{self.base_path}/{app_name}/{user_id}"

    def _is_session_expired(self, session_data: dict) -> bool:
        """Check if a session is expired based on TTL."""
        if self.ttl_days <= 0:
            return False
        
        last_modified = session_data.get("last_modified", 0)
        cutoff_timestamp = time.time() - (self.ttl_days * 24 * 3600)
        return last_modified < cutoff_timestamp

    async def _cleanup_old_sessions(self, app_name: str, user_id: str):
        """Remove old sessions based on TTL and session limit."""
        fs = self._get_fs()
        user_dir = self._get_user_dir(app_name, user_id)
        
        if not fs.exists(user_dir):
            return
        
        # List all session directories
        try:
            session_dirs = [d for d in fs.ls(user_dir, detail=False) if fs.isdir(d)]
        except Exception:
            return
        
        # Load session metadata for cleanup decisions
        sessions_with_time = []
        for session_dir in session_dirs:
            session_id = session_dir.split("/")[-1]
            session_path = self._get_session_path(app_name, user_id, session_id)
            
            try:
                if fs.exists(session_path):
                    with fs.open(session_path, 'r') as f:
                        session_data = json.load(f)
                        last_modified = session_data.get("last_modified", 0)
                        
                        # Check TTL
                        if self._is_session_expired(session_data):
                            # Delete expired session
                            fs.rm(session_dir, recursive=True)
                            continue
                        
                        sessions_with_time.append((session_id, last_modified))
            except Exception:
                continue
        
        # Enforce session limit: keep only the most recent sessions
        if len(sessions_with_time) > self.max_sessions_per_user:
            # Sort by last_modified (most recent first)
            sessions_with_time.sort(key=lambda x: x[1], reverse=True)
            
            # Delete excess sessions
            for session_id, _ in sessions_with_time[self.max_sessions_per_user:]:
                session_dir = f"{user_dir}/{session_id}"
                try:
                    fs.rm(session_dir, recursive=True)
                except Exception:
                    pass

    @staticmethod
    def _session_to_dict(session: Session) -> dict:
        """Convert a Session object to a dictionary for JSON serialization."""
        return {
            "id": session.id,
            "app_name": session.app_name,
            "user_id": session.user_id,
            "state": session.state,
            "events": [
                {
                    "content": event.content.model_dump() if event.content else None,
                    "author": event.author,
                    "timestamp": event.timestamp,
                }
                for event in session.events
            ],
            "last_modified": time.time()
        }

    @staticmethod
    def _dict_to_session(session_data: dict) -> Session:
        """Convert a dictionary back to a Session object."""
        from google.genai import types
        
        events = []
        for event_dict in session_data.get("events", []):
            content = None
            if event_dict.get("content"):
                content = types.Content(**event_dict["content"])
            
            events.append(Event(
                content=content,
                author=event_dict.get("author"),
                timestamp=event_dict.get("timestamp", 0)
            ))
        
        session = Session(
            id=session_data["id"],
            app_name=session_data["app_name"],
            user_id=session_data["user_id"],
            state=session_data.get("state", {}),
            events=events
        )
        
        return session

    @override
    async def create_session(
        self, 
        *, 
        app_name: str, 
        user_id: str, 
        state: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None
    ) -> Session:
        """Creates a new session with persistence."""
        async with self._lock:
            # Generate session ID if not provided
            if session_id is None:
                session_id = str(uuid.uuid4())
            
            # Create session object
            session = Session(
                id=session_id,
                app_name=app_name,
                user_id=user_id,
                state=state or {},
                events=[]
            )
            
            # Save to storage
            session_path = self._get_session_path(app_name, user_id, session_id)
            fs = self._get_fs()
            
            fs.makedirs(f"{self.base_path}/{app_name}/{user_id}/{session_id}", exist_ok=True)
            
            session_data = self._session_to_dict(session)
            with fs.open(session_path, 'w') as f:
                json.dump(session_data, f, indent=2)
            
            # Cleanup old sessions
            await self._cleanup_old_sessions(app_name, user_id)
            
            return session

    @override
    async def get_session(
        self, 
        *, 
        app_name: str, 
        session_id: str, 
        user_id: str,
        **kwargs
    ) -> Optional[Session]:
        """Retrieves a session from storage."""
        async with self._lock:
            session_path = self._get_session_path(app_name, user_id, session_id)
            fs = self._get_fs()
            
            try:
                if fs.exists(session_path):
                    with fs.open(session_path, 'r') as f:
                        session_data = json.load(f)
                        
                        # Check if expired
                        if self._is_session_expired(session_data):
                            # Delete expired session
                            session_dir = f"{self._get_user_dir(app_name, user_id)}/{session_id}"
                            fs.rm(session_dir, recursive=True)
                            return None
                        
                        return self._dict_to_session(session_data)
            except Exception:
                return None
            
            return None

    @override
    async def append_event(self, *, session: Session, event: Event) -> Event:
        """Appends an event to a session and persists it."""
        async with self._lock:
            # Add event to session
            session.events.append(event)
            
            # Update session state if event has state delta
            if hasattr(event, 'actions') and event.actions:
                if hasattr(event.actions, 'state_delta') and event.actions.state_delta:
                    session.state.update(event.actions.state_delta)
            
            # Save updated session to storage
            session_path = self._get_session_path(session.app_name, session.user_id, session.id)
            fs = self._get_fs()
            
            session_data = self._session_to_dict(session)
            with fs.open(session_path, 'w') as f:
                json.dump(session_data, f, indent=2)
            
            return event

    @override
    async def list_sessions(
        self, 
        *, 
        app_name: str, 
        user_id: Optional[str] = None
    ) -> ListSessionsResponse:
        """Lists all sessions for a user and app."""
        async with self._lock:
            if user_id is None:
                # List all users' sessions for this app
                # This is a more complex operation, return empty for now
                return ListSessionsResponse(sessions=[])
            
            # Cleanup before listing
            await self._cleanup_old_sessions(app_name, user_id)
            
            fs = self._get_fs()
            user_dir = self._get_user_dir(app_name, user_id)
            
            sessions = []
            
            if not fs.exists(user_dir):
                return ListSessionsResponse(sessions=[])
            
            try:
                session_dirs = [d for d in fs.ls(user_dir, detail=False) if fs.isdir(d)]
                
                for session_dir in session_dirs:
                    session_id = session_dir.split("/")[-1]
                    session_path = self._get_session_path(app_name, user_id, session_id)
                    
                    try:
                        if fs.exists(session_path):
                            with fs.open(session_path, 'r') as f:
                                session_data = json.load(f)
                                
                                # Skip expired sessions
                                if not self._is_session_expired(session_data):
                                    sessions.append(self._dict_to_session(session_data))
                    except Exception:
                        continue
                
                # Sort by last_modified (most recent first)
                sessions.sort(key=lambda s: s.events[-1].timestamp if s.events else 0, reverse=True)
                
            except Exception:
                pass
            
            return ListSessionsResponse(sessions=sessions)

    @override
    async def delete_session(
        self, 
        *, 
        app_name: str, 
        user_id: str, 
        session_id: str
    ) -> None:
        """Deletes a session and all its data."""
        async with self._lock:
            fs = self._get_fs()
            session_dir = f"{self._get_user_dir(app_name, user_id)}/{session_id}"
            
            try:
                if fs.exists(session_dir):
                    fs.rm(session_dir, recursive=True)
            except Exception as e:
                raise Exception(f"Failed to delete session {session_id}: {e}")
