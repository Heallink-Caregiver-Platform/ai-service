from pydantic import BaseModel, Field
from typing import Optional, List, Dict


class TriageRequest(BaseModel):
    age: int = Field(..., ge=0, le=130)
    came_alone: bool
    late_control_history: bool = False
    lives_alone: bool = False
    nurse_notes: str = Field(..., max_length=1000)


class TriageResponse(BaseModel):
    badges: List[str]
    scores: Dict[str, float]
    reasoning: str
    source: str  # "model" atau "rule_fallback"
    clinical_entities: Dict[str, List[str]] = Field(default_factory=dict)


class NERRequest(BaseModel):
    transcript: str = Field(..., max_length=5000)
    patient_name: Optional[str] = None
    visit_date: Optional[str] = None


class NERResponse(BaseModel):
    diagnosis: Optional[str] = None
    medication: Optional[str] = None
    control_schedule: Optional[str] = None
    instructions: Optional[str] = None
    summary_text: str
