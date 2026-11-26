"""Whether a requirement can be supported by available knowledge and tools.

A report records evidence and gaps. It does not invent a numeric score.
``status`` stays ``unknown`` until a later phase actually performs the check.
"""

from datetime import datetime
from enum import Enum

from pydantic import Field

from app.schemas.common import ForgeModel, new_id, utc_now


class GroundabilityStatus(str, Enum):
    """Outcome of a groundability check."""

    UNKNOWN = "unknown"
    GROUNDABLE = "groundable"
    PARTIALLY_GROUNDABLE = "partially_groundable"
    NOT_GROUNDABLE = "not_groundable"


class GroundabilityFinding(ForgeModel):
    """One claim from the requirement and the evidence for or against it."""

    topic: str = Field(min_length=1)
    supported: bool
    evidence: list[str] = Field(default_factory=list)
    gap: str | None = None


class GroundabilityReport(ForgeModel):
    """Assessment of one agent requirement.

    ``findings`` and ``missing_information`` should be filled from real
    sources. Leaving them empty means the check has not been done.
    """

    id: str = Field(default_factory=lambda: new_id("grd"))
    requirement_id: str = Field(min_length=1)
    status: GroundabilityStatus = GroundabilityStatus.UNKNOWN
    summary: str = ""
    findings: list[GroundabilityFinding] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    available_tools: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    assessed_at: datetime | None = None
