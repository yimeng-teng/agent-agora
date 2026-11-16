"""Local read-only web viewer for simulation archives."""

from .server import ArchiveStore, serve

__all__ = ["ArchiveStore", "serve"]
