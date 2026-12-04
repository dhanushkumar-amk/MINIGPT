"""Shared text chat message schema."""
from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    role: str = Field(pattern='^(system|user|assistant)$')
    content: str = Field(min_length=1, max_length=100000)


def format_chat_prompt(messages: list[ChatMessage], *, qa_finetuned: bool = False) -> str:
    if qa_finetuned:
        return '<bos>\n'+''.join(f'<{m.role}>\n{m.content.strip()}\n' for m in messages)+'<assistant>\n'
    return '\n'.join(f'<{m.role}> {m.content.strip()}' for m in messages)+'\n<assistant>'
