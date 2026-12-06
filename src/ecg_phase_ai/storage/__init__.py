"""SQLite storage layer (see docs/ARCHITECTURE.md, section 9)."""

from .database import (
    StorageError,
    initialize_schema,
    open_database,
    resolve_database_path,
    write_transaction,
)
from .repository import (
    KNOWN_COMMANDS,
    Command,
    CommandRepository,
    LiveState,
    LiveStateRepository,
)
from .schema import SCHEMA_VERSION

__all__ = [
    "KNOWN_COMMANDS",
    "SCHEMA_VERSION",
    "Command",
    "CommandRepository",
    "LiveState",
    "LiveStateRepository",
    "StorageError",
    "initialize_schema",
    "open_database",
    "resolve_database_path",
    "write_transaction",
]
