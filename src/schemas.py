from pydantic import BaseModel, Field, field_validator

class PredictRequest(BaseModel):
    age: float = Field(..., ge=18, le=120, description="Age in years")
    gender: int = Field(..., ge=1, le=2, description="1=Male, 2=Female")
    sleep_hours: float = Field(..., ge=0, le=24)
    sleep_disorder: int = Field(..., ge=1, le=2, description="1=Yes, 2=No")
    systolic_bp: float = Field(..., ge=60, le=300)
    diastolic_bp: float = Field(..., ge=40, le=200)


    # Example: reject nonsense values
    @field_validator('systolic_bp')
    @classmethod
    def sys_gt_dia(cls, v, info):
        dia = info.data.get('diastolic_bp')  
        if dia is not None and v <= dia:
            raise ValueError(f"Systolic ({v}) must be greater than diastolic ({dia})")
        return v


class FeatureEffect(BaseModel):
    feature: str
    display_name: str
    direction: str       # "higher" or "lower"
    effect_pct: float
    message: str

class PredictResponse(BaseModel):
    risk_5yr_full: float
    risk_5yr_age_baseline: float
    risk_difference: float
    explanation: list[FeatureEffect]