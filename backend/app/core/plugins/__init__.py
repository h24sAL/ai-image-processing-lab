"""Plugin loading for user-defined algorithms."""

from app.core.plugins.loader import discover_plugin_dir, load_plugins

__all__ = ["discover_plugin_dir", "load_plugins"]
