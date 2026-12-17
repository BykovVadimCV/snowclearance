"""Backwards-compatible alias package forwarding `roofcheck_service` imports to `snowclearance`."""
from snowclearance.config import Config
from snowclearance.inference.engine import RoofCheckEngine
from snowclearance.service.app import app

__all__ = ["Config", "RoofCheckEngine", "app"]
