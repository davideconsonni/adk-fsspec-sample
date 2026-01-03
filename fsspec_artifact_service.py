import json
import asyncio
import time
import base64
from typing import Optional, Dict, Any, List
from datetime import datetime
from typing_extensions import override
import fsspec

from google.adk.artifacts.base_artifact_service import BaseArtifactService, ArtifactVersion
from google.genai import types
from google.adk.errors.input_validation_error import InputValidationError


class FsspecArtifactService(BaseArtifactService):
    """A persistent artifact service using fsspec for storage.
    
    Stores artifact data to filesystem or cloud storage via fsspec,
    similar to how FsspecMemoryService and FsspecSessionService work.
    
    Storage structure:
        {base_path}/{app_name}/{user_id}/user/{filename}/v{version}/
            - artifact.json (metadata)
            - data.bin (binary data)
        {base_path}/{app_name}/{user_id}/{session_id}/{filename}/v{version}/
            - artifact.json (metadata)
            - data.bin (binary data)
    
    Features:
        - Versioning: Each save creates a new version
        - User-scoped and session-scoped artifacts
        - Binary data storage
        - Custom metadata support
    
    Args:
        base_path: Base path for storage (default: "./artifact_data")
                   Can be local path or cloud storage (gs://, s3://, etc.)
        **storage_options: Additional options for fsspec filesystem
    """

    def __init__(
        self, 
        base_path: str = "./artifact_data",
        **storage_options
    ):
        self.base_path = base_path.rstrip("/")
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

    def _file_has_user_namespace(self, filename: str) -> bool:
        """Checks if the filename has a user namespace."""
        return filename.startswith("user:")

    def _artifact_path(
        self,
        app_name: str,
        user_id: str,
        filename: str,
        session_id: Optional[str],
    ) -> str:
        """Constructs the artifact base path."""
        if self._file_has_user_namespace(filename):
            return f"{self.base_path}/{app_name}/{user_id}/user/{filename}"

        if session_id is None:
            raise InputValidationError(
                "Session ID must be provided for session-scoped artifacts."
            )
        return f"{self.base_path}/{app_name}/{user_id}/{session_id}/{filename}"

    def _get_version_path(self, artifact_path: str, version: int) -> str:
        """Get the path for a specific version."""
        return f"{artifact_path}/v{version}"

    def _get_latest_version(self, artifact_path: str) -> int:
        """Get the latest version number for an artifact."""
        fs = self._get_fs()
        
        if not fs.exists(artifact_path):
            return -1
        
        try:
            # List all version directories
            versions = []
            for entry in fs.ls(artifact_path, detail=False):
                dirname = entry.split("/")[-1]
                if dirname.startswith("v") and dirname[1:].isdigit():
                    versions.append(int(dirname[1:]))
            
            return max(versions) if versions else -1
        except Exception:
            return -1

    @staticmethod
    def _part_to_dict(part: types.Part) -> dict:
        """Convert a Part object to a dictionary for storage."""
        result = {}
        
        if hasattr(part, 'text') and part.text:
            result['text'] = part.text
        if hasattr(part, 'inline_data') and part.inline_data:
            # Encode binary data as base64 for JSON serialization
            data = part.inline_data.data
            if isinstance(data, bytes):
                data = base64.b64encode(data).decode('utf-8')
            result['inline_data'] = {
                'mime_type': part.inline_data.mime_type,
                'data': data
            }
        if hasattr(part, 'file_data') and part.file_data:
            result['file_data'] = {
                'mime_type': part.file_data.mime_type,
                'file_uri': part.file_data.file_uri
            }
        
        return result

    @staticmethod
    def _dict_to_part(data: dict) -> types.Part:
        """Convert a dictionary back to a Part object."""
        if 'text' in data:
            return types.Part(text=data['text'])
        elif 'inline_data' in data:
            # Decode base64 data back to bytes
            blob_data = data['inline_data']['data']
            if isinstance(blob_data, str):
                blob_data = base64.b64decode(blob_data)
            return types.Part(
                inline_data=types.Blob(
                    mime_type=data['inline_data']['mime_type'],
                    data=blob_data
                )
            )
        elif 'file_data' in data:
            return types.Part(
                file_data=types.FileData(
                    mime_type=data['file_data']['mime_type'],
                    file_uri=data['file_data']['file_uri']
                )
            )
        else:
            return types.Part()

    @override
    async def save_artifact(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        artifact: types.Part,
        session_id: Optional[str] = None,
        custom_metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Saves an artifact to storage with versioning."""
        async with self._lock:
            artifact_path = self._artifact_path(app_name, user_id, filename, session_id)
            fs = self._get_fs()
            
            # Get next version number
            latest_version = self._get_latest_version(artifact_path)
            new_version = latest_version + 1
            
            version_path = self._get_version_path(artifact_path, new_version)
            fs.makedirs(version_path, exist_ok=True)
            
            # Determine mime_type
            mime_type = None
            if hasattr(artifact, 'inline_data') and artifact.inline_data:
                mime_type = artifact.inline_data.mime_type
            elif hasattr(artifact, 'file_data') and artifact.file_data:
                mime_type = artifact.file_data.mime_type
            
            # Create artifact version metadata
            artifact_version = ArtifactVersion(
                version=new_version,
                canonical_uri=f"{artifact_path}/v{new_version}",
                custom_metadata=custom_metadata or {},
                create_time=time.time(),
                mime_type=mime_type
            )
            
            # Save metadata
            metadata_path = f"{version_path}/artifact.json"
            metadata = {
                "version": artifact_version.version,
                "canonical_uri": artifact_version.canonical_uri,
                "custom_metadata": artifact_version.custom_metadata,
                "create_time": artifact_version.create_time,
                "mime_type": artifact_version.mime_type,
                "part_data": self._part_to_dict(artifact)
            }
            
            with fs.open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            return new_version

    @override
    async def load_artifact(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        session_id: Optional[str] = None,
        version: Optional[int] = None,
    ) -> Optional[types.Part]:
        """Loads an artifact from storage."""
        async with self._lock:
            artifact_path = self._artifact_path(app_name, user_id, filename, session_id)
            fs = self._get_fs()
            
            # Determine version to load
            if version is None:
                version = self._get_latest_version(artifact_path)
                if version == -1:
                    return None
            
            version_path = self._get_version_path(artifact_path, version)
            metadata_path = f"{version_path}/artifact.json"
            
            try:
                if fs.exists(metadata_path):
                    with fs.open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                        return self._dict_to_part(metadata['part_data'])
            except Exception:
                return None
            
            return None

    @override
    async def list_artifact_keys(
        self, 
        *, 
        app_name: str, 
        user_id: str, 
        session_id: Optional[str] = None
    ) -> List[str]:
        """Lists all artifact filenames within a session or user scope."""
        async with self._lock:
            fs = self._get_fs()
            artifact_keys = []
            
            # List user-scoped artifacts
            user_artifacts_path = f"{self.base_path}/{app_name}/{user_id}/user"
            if fs.exists(user_artifacts_path):
                try:
                    for entry in fs.ls(user_artifacts_path, detail=False):
                        filename = entry.split("/")[-1]
                        artifact_keys.append(filename)
                except Exception:
                    pass
            
            # List session-scoped artifacts if session_id provided
            if session_id:
                session_artifacts_path = f"{self.base_path}/{app_name}/{user_id}/{session_id}"
                if fs.exists(session_artifacts_path):
                    try:
                        for entry in fs.ls(session_artifacts_path, detail=False):
                            filename = entry.split("/")[-1]
                            artifact_keys.append(filename)
                    except Exception:
                        pass
            
            return artifact_keys

    @override
    async def delete_artifact(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        session_id: Optional[str] = None,
    ) -> None:
        """Deletes an artifact (all versions)."""
        async with self._lock:
            artifact_path = self._artifact_path(app_name, user_id, filename, session_id)
            fs = self._get_fs()
            
            try:
                if fs.exists(artifact_path):
                    fs.rm(artifact_path, recursive=True)
            except Exception as e:
                raise Exception(f"Failed to delete artifact {filename}: {e}")

    @override
    async def list_versions(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        session_id: Optional[str] = None,
    ) -> List[int]:
        """Lists all versions of an artifact."""
        async with self._lock:
            artifact_path = self._artifact_path(app_name, user_id, filename, session_id)
            fs = self._get_fs()
            
            if not fs.exists(artifact_path):
                return []
            
            try:
                versions = []
                for entry in fs.ls(artifact_path, detail=False):
                    dirname = entry.split("/")[-1]
                    if dirname.startswith("v") and dirname[1:].isdigit():
                        versions.append(int(dirname[1:]))
                
                return sorted(versions)
            except Exception:
                return []

    @override
    async def list_artifact_versions(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        session_id: Optional[str] = None,
    ) -> List[ArtifactVersion]:
        """Lists all versions and their metadata for a specific artifact."""
        async with self._lock:
            artifact_path = self._artifact_path(app_name, user_id, filename, session_id)
            fs = self._get_fs()
            
            if not fs.exists(artifact_path):
                return []
            
            versions_metadata = []
            
            try:
                for entry in fs.ls(artifact_path, detail=False):
                    dirname = entry.split("/")[-1]
                    if dirname.startswith("v") and dirname[1:].isdigit():
                        version_num = int(dirname[1:])
                        metadata_path = f"{entry}/artifact.json"
                        
                        if fs.exists(metadata_path):
                            with fs.open(metadata_path, 'r') as f:
                                metadata = json.load(f)
                                artifact_version = ArtifactVersion(
                                    version=metadata['version'],
                                    canonical_uri=metadata['canonical_uri'],
                                    custom_metadata=metadata.get('custom_metadata', {}),
                                    create_time=metadata.get('create_time', 0),
                                    mime_type=metadata.get('mime_type')
                                )
                                versions_metadata.append(artifact_version)
                
                # Sort by version number
                versions_metadata.sort(key=lambda v: v.version)
                return versions_metadata
            except Exception:
                return []

    @override
    async def get_artifact_version(
        self,
        *,
        app_name: str,
        user_id: str,
        filename: str,
        session_id: Optional[str] = None,
        version: Optional[int] = None,
    ) -> Optional[ArtifactVersion]:
        """Gets the metadata for a specific version of an artifact."""
        async with self._lock:
            artifact_path = self._artifact_path(app_name, user_id, filename, session_id)
            fs = self._get_fs()
            
            # Determine version to load
            if version is None:
                version = self._get_latest_version(artifact_path)
                if version == -1:
                    return None
            
            version_path = self._get_version_path(artifact_path, version)
            metadata_path = f"{version_path}/artifact.json"
            
            try:
                if fs.exists(metadata_path):
                    with fs.open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                        return ArtifactVersion(
                            version=metadata['version'],
                            canonical_uri=metadata['canonical_uri'],
                            custom_metadata=metadata.get('custom_metadata', {}),
                            create_time=metadata.get('create_time', 0),
                            mime_type=metadata.get('mime_type')
                        )
            except Exception:
                return None
            
            return None
