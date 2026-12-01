from pydantic import BaseModel, Field


class BGMSeparationResult(BaseModel):
    instrumental_file: str = Field(..., description="Instrumental file name")
    vocal_file: str = Field(..., description="Vocal file name")
