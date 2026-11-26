"""A record of a proposed or applied change to an agent.

Optimization records point at evaluation results that motivated the change.
They do not store a made-up improvement percentage.
"""

from datetime import datetime
from enum import Enum

from pydantic import Field

from app.schemas.common import ForgeModel, new_id, utc_now


class OptimizationStatus(str, Enum):
    """Whether a change is only proposed, or has been applied or rejected."""

    PROPOSED = "proposed"
    APPLIED = "applied"
    REJECTED = "rejected"


class OptimizationChange(ForgeModel):
    """One field of an agent definition before and after a change."""

    field: str = Field(min_length=1)
    before: str
    after: str
    reason: str = Field(min_length=1)


class OptimizationRecord(ForgeModel):
    """Trace from evaluation evidence to an agent change.

    ``evaluation_result_ids`` should list results that were actually produced.
    An empty list means the proposal does not yet cite evidence.
    """

    id: str = Field(default_factory=lambda: new_id("opt"))
    agent_id: str = Field(min_length=1)
    from_version: int = Field(ge=1)
    to_version: int | None = Field(default=None, ge=1)
    evaluation_result_ids: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    changes: list[OptimizationChange] = Field(default_factory=list)
    status: OptimizationStatus = OptimizationStatus.PROPOSED
    created_at: datetime = Field(default_factory=utc_now)
