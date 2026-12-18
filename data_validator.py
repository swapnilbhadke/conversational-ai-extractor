
from pydantic import BaseModel, Field, field_validator


_EMPTY_PLACEHOLDERS = {"null", "none", "n/a", "na", "not mentioned", "unknown"}


class StudentInfo(BaseModel):
    """Structured student information extracted from text or voice input."""

    name: str | None = None
    college: str | None = None
    degree: str | None = None
    department: str | None = None
    academic_year: int | None = Field(default=None, ge=1, le=4)
    hobbies: list[str] = Field(default_factory=list)

    @field_validator("name", "college", "degree", "department", mode="before")
    @classmethod
    def clean_text(cls, value):
        if value is None:
            return None

        if isinstance(value, str):
            cleaned = " ".join(value.strip().split())
            if not cleaned or cleaned.lower() in _EMPTY_PLACEHOLDERS:
                return None
            return cleaned

        return value

    @field_validator("academic_year", mode="before")
    @classmethod
    def clean_academic_year(cls, value):
        if value is None:
            return None

        if isinstance(value, bool):
            raise ValueError("academic_year must be an integer between 1 and 4")

        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned or cleaned.lower() in _EMPTY_PLACEHOLDERS:
                return None
            return cleaned

        return value

    @field_validator("hobbies", mode="before")
    @classmethod
    def clean_hobbies(cls, value):
        if value is None:
            return []

        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned or cleaned.lower() in _EMPTY_PLACEHOLDERS or cleaned == "[]":
                return []
            value = [cleaned]

        if not isinstance(value, (list, tuple, set)):
            raise ValueError("hobbies must be a list of strings")

        cleaned_hobbies = []
        for hobby in value:
            if isinstance(hobby, str):
                item = " ".join(hobby.strip().split())
                if item and item.lower() not in _EMPTY_PLACEHOLDERS:
                    cleaned_hobbies.append(item)

        return cleaned_hobbies
