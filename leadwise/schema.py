"""Shared input contract for generation, scoring and HTTP."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "enquiries.csv"
MODEL = ROOT / "artifacts" / "pipeline.joblib"
REPORTS = ROOT / "reports"
COURSES = ("JEE", "NEET", "UPSC", "CAT")
SOURCES = ("Referral", "Walk-in", "Instagram", "Website")
CITIES = ("Hyderabad", "Pune", "Chennai", "Bengaluru")
EXAMPLE = {
    "course": "JEE",
    "source": "Referral",
    "location": "Hyderabad",
    "age_minutes": 0,
    "response_time_minutes": None,
    "follow_ups": 0,
}


class Enquiry(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, json_schema_extra={"examples": [EXAMPLE]}
    )
    course: Literal[*COURSES]
    source: Literal[*SOURCES]
    location: Literal[*CITIES]
    age_minutes: int = Field(ge=0, le=2880, description="Minutes since the enquiry arrived")
    response_time_minutes: int | None = Field(
        default=None,
        ge=0,
        le=2880,
        description="Time to first reply. Omit or use null if unanswered.",
    )
    follow_ups: int = Field(ge=0, le=4, description="Additional contacts after first reply")

    @model_validator(mode="after")
    def check_timeline(self):
        t = self.response_time_minutes
        if t is None and self.follow_ups:
            raise ValueError("An unanswered enquiry cannot have follow-ups.")
        if t is not None and t > self.age_minutes:
            raise ValueError("First reply cannot take longer than the enquiry age.")
        if self.follow_ups and t + self.follow_ups * 60 > self.age_minutes:
            raise ValueError("Allow at least one hour per follow-up after the first reply.")
        return self


FIELDS = list(Enquiry.model_fields)


class Reason(BaseModel):
    feature: Literal["course", "source", "age_minutes", "response_time_minutes", "follow_ups"]
    observed: str
    direction: Literal["Higher", "Lower", "Neutral"]


class Prediction(BaseModel):
    lead_score: int = Field(ge=0, le=100)
    priority: Literal["High", "Medium", "Low"]
    suggested_action: Literal["Call today", "Send fee details", "Follow up in 3 days"]
    reasons: list[Reason] = Field(min_length=3, max_length=3)
    probability: float = Field(ge=0, le=1, description="Estimated chance of joining in 30 days")
