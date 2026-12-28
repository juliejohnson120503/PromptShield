"""
Secure Local Mapping Store for PromptShield AI.
Maintains session-isolated mappings between semantic placeholders and their
raw sensitive values on the local user side.

CRITICAL SECURITY PRINCIPLE:
The mapping store resides exclusively on the client/local environment
and is never transmitted to external LLMs.
Persisted mappings are encrypted at rest and expire automatically after TTL.
"""

import base64
import ctypes
import ctypes.wintypes
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Optional, Any
from backend.models import EntityType

logger = logging.getLogger(__name__)

MAPPINGS_FILE = Path(__file__).parent / ".session_mappings.enc"
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_DPAPI_ENTROPY = b"PromptShield-MappingStore-v1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_protect(plaintext: bytes) -> bytes:
    """Encrypt bytes using Windows DPAPI tied to the current Windows user."""
    in_blob = _DataBlob(len(plaintext), ctypes.create_string_buffer(plaintext, len(plaintext)))
    entropy_blob = _DataBlob(
        len(_DPAPI_ENTROPY),
        ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY)),
    )
    out_blob = _DataBlob()
    ok = ctypes.windll.crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "PromptShieldSessionMappings",
        ctypes.byref(entropy_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("Windows DPAPI CryptProtectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(ciphertext: bytes) -> bytes:
    """Decrypt bytes previously encrypted by Windows DPAPI."""
    in_blob = _DataBlob(len(ciphertext), ctypes.create_string_buffer(ciphertext, len(ciphertext)))
    entropy_blob = _DataBlob(
        len(_DPAPI_ENTROPY),
        ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY)),
    )
    out_blob = _DataBlob()
    ok = ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(entropy_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("Windows DPAPI CryptUnprotectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(out_blob.pbData)


def _get_fernet_cipher():
    """Return a Fernet cipher if cryptography + PROMPTSHIELD_MAPPING_KEY are available."""
    key = os.environ.get("PROMPTSHIELD_MAPPING_KEY", "").strip()
    if not key:
        return None
    try:
        from cryptography.fernet import Fernet
        return Fernet(key.encode("utf-8"))
    except Exception:
        return None


def _encrypt_payload(plaintext: bytes) -> Optional[Dict[str, Any]]:
    """Encrypt serialized mapping store using Fernet (if configured) or Windows DPAPI."""
    fernet = _get_fernet_cipher()
    if fernet is not None:
        token = fernet.encrypt(plaintext)
        return {"v": 1, "alg": "fernet", "ciphertext": token.decode("ascii")}

    if sys.platform == "win32":
        raw_ct = _dpapi_protect(plaintext)
        return {"v": 1, "alg": "dpapi", "ciphertext": base64.b64encode(raw_ct).decode("ascii")}

    return None


def _decrypt_payload(envelope: Dict[str, Any]) -> Optional[bytes]:
    """Decrypt an encrypted mapping store envelope."""
    alg = envelope.get("alg")
    ct = envelope.get("ciphertext")
    if not isinstance(ct, str):
        return None

    if alg == "fernet":
        fernet = _get_fernet_cipher()
        if fernet is None:
            return None
        return fernet.decrypt(ct.encode("ascii"))

    if alg == "dpapi" and sys.platform == "win32":
        raw_ct = base64.b64decode(ct.encode("ascii"))
        return _dpapi_unprotect(raw_ct)

    return None


class MappingStore:
    """
    Session-isolated mapping repository for PromptShield AI.
    Maps placeholders (e.g. <EMAIL_1>) to raw sensitive text.
    Maintains in-memory state with encrypted local disk persistence and
    automatic TTL-based expiration.
    """

    def __init__(
        self,
        persist: bool = True,
        ttl_seconds: Optional[int] = None,
        max_sessions: Optional[int] = None,
        mappings_file: Optional[Path] = None,
    ):
        # Format: {session_id: {placeholder: {"raw_value": str, "entity_type": EntityType, ...}}}
        self._lock = threading.RLock()
        self._store: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._session_timestamps: Dict[str, float] = {}
        self._last_session_id: Optional[str] = None
        self._persist: bool = persist
        self._mappings_file: Path = mappings_file or MAPPINGS_FILE

        if ttl_seconds is not None:
            self._ttl_seconds = ttl_seconds
        else:
            try:
                self._ttl_seconds = int(os.environ.get("PROMPTSHIELD_SESSION_TTL_SECONDS", "3600"))
            except ValueError:
                self._ttl_seconds = 3600

        if max_sessions is not None:
            self._max_sessions = max_sessions
        else:
            try:
                self._max_sessions = int(os.environ.get("PROMPTSHIELD_MAX_SESSIONS", "500"))
            except ValueError:
                self._max_sessions = 500

        if self._persist:
            self._load_from_disk()

    def _prune_expired_locked(self) -> bool:
        """Remove expired or excess sessions. Caller must hold self._lock."""
        now = time.time()
        removed = False

        if self._ttl_seconds > 0:
            expired_sids = [
                sid
                for sid in list(self._store.keys())
                if (now - self._session_timestamps.get(sid, now)) > self._ttl_seconds
            ]
            for sid in expired_sids:
                self._store.pop(sid, None)
                self._session_timestamps.pop(sid, None)
                if self._last_session_id == sid:
                    self._last_session_id = None
                removed = True

        if self._max_sessions > 0 and len(self._store) > self._max_sessions:
            # Evict oldest-accessed sessions first
            ordered = sorted(
                self._store.keys(),
                key=lambda s: self._session_timestamps.get(s, 0.0),
            )
            excess = len(self._store) - self._max_sessions
            for sid in ordered[:excess]:
                self._store.pop(sid, None)
                self._session_timestamps.pop(sid, None)
                if self._last_session_id == sid:
                    self._last_session_id = None
                removed = True

        if self._last_session_id not in self._store:
            self._last_session_id = list(self._store.keys())[-1] if self._store else None

        return removed

    def cleanup_expired_sessions(self) -> int:
        """Publicly trigger expiration cleanup and return remaining session count."""
        with self._lock:
            changed = self._prune_expired_locked()
            if changed:
                self._persist_to_disk()
            return len(self._store)

    def _persist_to_disk(self) -> None:
        """Atomically encrypt and persist in-memory mappings to local store."""
        if not self._persist:
            return
        try:
            with self._lock:
                serializable_sessions = {}
                for sid, ph_map in self._store.items():
                    serializable_sessions[sid] = {}
                    for ph, data in ph_map.items():
                        entry = dict(data)
                        et = entry.get("entity_type")
                        if isinstance(et, EntityType):
                            entry["entity_type"] = et.value
                        serializable_sessions[sid][ph] = entry

                payload_obj = {
                    "sessions": serializable_sessions,
                    "timestamps": dict(self._session_timestamps),
                }
                plaintext = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")

            envelope = _encrypt_payload(plaintext)
            if envelope is None:
                logger.warning(
                    "[MappingStore] Disk persistence skipped: no encryption backend available "
                    "(configure PROMPTSHIELD_MAPPING_KEY with cryptography installed)."
                )
                return

            target_dir = self._mappings_file.parent
            target_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".ps_map_", suffix=".tmp", dir=str(target_dir))
            try:
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(envelope, f)
                os.replace(tmp_path, self._mappings_file)
                try:
                    os.chmod(self._mappings_file, 0o600)
                except OSError:
                    pass
            except Exception:
                if os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                raise
        except Exception as e:
            logger.debug("[MappingStore] Could not persist encrypted store (%s)", type(e).__name__)

    def _load_from_disk(self) -> None:
        """Load and decrypt persisted session mappings from disk on startup."""
        if not self._mappings_file.exists():
            return
        try:
            with open(self._mappings_file, "r", encoding="utf-8") as f:
                raw_obj = json.load(f)

            if not isinstance(raw_obj, dict) or "ciphertext" not in raw_obj:
                logger.warning("[MappingStore] Ignoring unencrypted or malformed mapping file.")
                return

            plaintext = _decrypt_payload(raw_obj)
            if plaintext is None:
                logger.warning("[MappingStore] Unable to decrypt persisted mapping file; starting fresh.")
                return

            decoded = json.loads(plaintext.decode("utf-8"))
            raw_store = decoded.get("sessions", {})
            timestamps = decoded.get("timestamps", {})
            now = time.time()

            with self._lock:
                for sid, ph_map in raw_store.items():
                    if not isinstance(sid, str) or not _SESSION_ID_RE.fullmatch(sid):
                        continue
                    self._store[sid] = {}
                    self._session_timestamps[sid] = float(timestamps.get(sid, now))
                    for ph, data in ph_map.items():
                        entry = dict(data)
                        et_val = entry.get("entity_type")
                        if et_val:
                            try:
                                entry["entity_type"] = EntityType(et_val)
                            except ValueError:
                                entry["entity_type"] = EntityType.PII_OTHER
                        self._store[sid][ph] = entry
                    self._last_session_id = sid

                if self._prune_expired_locked():
                    self._persist_to_disk()
        except Exception as e:
            logger.debug("[MappingStore] Could not load from disk (%s)", type(e).__name__)

    def get_most_recent_session_id(self) -> Optional[str]:
        """Return the most recently created or updated non-expired session ID."""
        with self._lock:
            self._prune_expired_locked()
            if self._last_session_id and self._last_session_id in self._store:
                return self._last_session_id
            if self._store:
                return list(self._store.keys())[-1]
            return None

    def create_session(self, session_id: Optional[str] = None) -> str:
        """Create a new session container if it does not exist."""
        if session_id is not None:
            if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
                raise ValueError("Invalid session_id format")
            sid = session_id
        else:
            sid = str(uuid.uuid4())

        with self._lock:
            self._prune_expired_locked()
            if sid not in self._store:
                self._store[sid] = {}
            self._session_timestamps[sid] = time.time()
            self._last_session_id = sid
            return sid

    def store_mapping(
        self,
        session_id: str,
        placeholder: str,
        raw_value: str,
        entity_type: EntityType,
        normalized_value: Optional[str] = None,
        entity_id: Optional[str] = None,
        native_label: Optional[str] = None,
        policy_decision: Optional[str] = None,
        disclosure_allowed: bool = True,
        is_first_party: Optional[bool] = None,
        provenance: str = "TRUSTED_USER",
        is_trusted_provenance: bool = True,
    ) -> None:
        """Register a placeholder to raw value association with security metadata under a session."""
        with self._lock:
            if session_id not in self._store:
                self.create_session(session_id)
            else:
                self._prune_expired_locked()
                if session_id not in self._store:
                    self.create_session(session_id)

            self._store[session_id][placeholder] = {
                "placeholder": placeholder,
                "raw_value": raw_value,
                "entity_type": entity_type,
                "normalized_value": normalized_value or raw_value,
                "entity_id": entity_id or f"{entity_type.value}:{normalized_value or raw_value}",
                "native_label": native_label or entity_type.value.lower(),
                "policy_decision": policy_decision or "MASK",
                "disclosure_allowed": disclosure_allowed,
                "is_first_party": is_first_party,
                "provenance": provenance,
                "is_trusted_provenance": is_trusted_provenance,
            }
            self._session_timestamps[session_id] = time.time()
            self._last_session_id = session_id
            self._persist_to_disk()

    def register_mapping(
        self,
        session_id: str,
        placeholder: str,
        raw_value: str,
        entity_type: Optional[EntityType] = None,
        normalized_value: Optional[str] = None,
        entity_id: Optional[str] = None,
        native_label: Optional[str] = None,
        policy_decision: Optional[str] = None,
        disclosure_allowed: bool = True,
        is_first_party: Optional[bool] = None,
        provenance: str = "TRUSTED_USER",
        is_trusted_provenance: bool = True,
    ) -> None:
        """Convenience alias for store_mapping."""
        et = entity_type or EntityType.PII_OTHER
        self.store_mapping(
            session_id=session_id,
            placeholder=placeholder,
            raw_value=raw_value,
            entity_type=et,
            normalized_value=normalized_value,
            entity_id=entity_id,
            native_label=native_label,
            policy_decision=policy_decision,
            disclosure_allowed=disclosure_allowed,
            is_first_party=is_first_party,
            provenance=provenance,
            is_trusted_provenance=is_trusted_provenance,
        )

    def get_mappings(self, session_id: str) -> Dict[str, str]:
        """
        Return a simple dictionary of {placeholder: raw_value} for a session.
        Returns an empty dict if the session does not exist or has expired.
        """
        with self._lock:
            if self._prune_expired_locked():
                self._persist_to_disk()
            if session_id not in self._store:
                return {}
            self._session_timestamps[session_id] = time.time()
            return {
                ph: data["raw_value"]
                for ph, data in self._store[session_id].items()
            }

    def get_mapping_details(self, session_id: str) -> Dict[str, Dict[str, Any]]:
        """Return full metadata mapping for a session."""
        with self._lock:
            if self._prune_expired_locked():
                self._persist_to_disk()
            if session_id not in self._store:
                return {}
            self._session_timestamps[session_id] = time.time()
            return {ph: dict(det) for ph, det in self._store[session_id].items()}

    def get_raw_value(self, session_id: str, placeholder: str) -> Optional[str]:
        """Retrieve the raw sensitive value for a given placeholder in a session."""
        with self._lock:
            if self._prune_expired_locked():
                self._persist_to_disk()
            session_data = self._store.get(session_id)
            if not session_data:
                return None
            self._session_timestamps[session_id] = time.time()
            item = session_data.get(placeholder)
            return item["raw_value"] if item else None

    def clear_session(self, session_id: str) -> bool:
        """Delete session data from local store."""
        with self._lock:
            if session_id in self._store:
                del self._store[session_id]
                self._session_timestamps.pop(session_id, None)
                if self._last_session_id == session_id:
                    self._last_session_id = list(self._store.keys())[-1] if self._store else None
                self._persist_to_disk()
                return True
            return False

    def session_count(self) -> int:
        """Number of active non-expired sessions stored locally."""
        with self._lock:
            if self._prune_expired_locked():
                self._persist_to_disk()
            return len(self._store)
