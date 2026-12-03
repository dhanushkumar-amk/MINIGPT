"""Shared text chat message schema."""
from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    role: str = Field(pattern='^(system|user|assistant)$')
    content: str = Field(min_length=1, max_length=100000)
