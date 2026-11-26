"""Small helpers shared by every ForgeAI schema."""

from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, ConfigDict


def utc_now() -> datetime:
    """Current time in UTC, with timezone info attached."""

    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Build a short id such as ``req_a1b2c3d4e5f6``.

    The prefix tells a reader which kind of record the id belongs to.
    """

    return f"{prefix}_{uuid4().hex[:12]}"


class ForgeModel(BaseModel):
    """Base model for artifacts saved to disk.

    Unknown fields are rejected so a typo in a JSON file fails loudly instead
    of being ignored. Strings are stripped of surrounding whitespace.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
