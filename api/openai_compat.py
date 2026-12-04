"""Text-only OpenAI completion protocol subset backed by the shared scheduler."""
import json
import time
import uuid

import torch
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from api.server_types import ChatMessage, format_chat_prompt


class Completion(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: str
    prompt: str = Field(min_length=1, max_length=100000)
    max_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=1., ge=0, le=5)
    top_p: float = Field(default=1., gt=0, le=1)
    seed: int | None = None
    stream: bool = False
    n: int = Field(default=1, ge=1, le=1)


class ChatCompletion(Completion):
    prompt: str = Field(default='', max_length=0)
    messages: list[ChatMessage] = Field(min_length=1, max_length=128)


def install(app, prepare_ids, generation_options, submit, generation_request):
    from fastapi import Request
    @app.get('/v1/models')
    async def models(request: Request):
        return {'object': 'list', 'data': [{'id': request.app.state.config.name, 'object': 'model', 'created': 0, 'owned_by': 'local'}]}

    async def execute(body, request, chat):
        if body.model != request.app.state.config.name:
            raise HTTPException(404, 'Unknown model')
        prompt = format_chat_prompt(body.messages, qa_finetuned=bool(request.app.state.model_info.get('qa_finetuned'))) if chat else body.prompt
        model, tokenizer, ids, count = prepare_ids(request, prompt)
        options = generation_options(request, generation_request(prompt=prompt, max_new_tokens=body.max_tokens,
            temperature=body.temperature, top_p=body.top_p, seed=body.seed))
        job = submit(request, ids, options)
        identifier = ('chatcmpl-' if chat else 'cmpl-') + uuid.uuid4().hex
        created = int(time.time())
        def envelope(choice, streaming=False):
            return dict(id=identifier, object='chat.completion.chunk' if chat and streaming else 'chat.completion' if chat else 'text_completion',
                        created=created, model=body.model, choices=[choice])
        def reason(tokens):
            return 'stop' if tokens and tokens[-1] == options['eos_token_id'] else 'length'
        if body.stream:
            async def events():
                emitted = ''
                try:
                    if chat:
                        yield 'data: '+json.dumps(envelope(dict(index=0, delta={'role': 'assistant', 'content': ''}, finish_reason=None), True))+'\n\n'
                    async for tokens, done in request.app.state.scheduler.results(job, request):
                        text = tokenizer.decode(tokens, skip_special_tokens=True)
                        # Defer incomplete UTF-8 replacement characters until a later token.
                        safe = text if done else text.rstrip('\ufffd')
                        delta = safe[len(emitted):]
                        emitted = safe
                        choice = dict(index=0, finish_reason=reason(tokens) if done else None)
                        choice.update({'delta': {'content': delta}} if chat else {'text': delta, 'logprobs': None})
                        yield 'data: '+json.dumps(envelope(choice, True), ensure_ascii=False)+'\n\n'
                    yield 'data: [DONE]\n\n'
                except Exception:
                    yield 'data: '+json.dumps({'error': {'message': 'Generation failed', 'type': 'server_error', 'code': 'generation_failed'}})+'\n\n'
                finally:
                    job.cancelled = True
            return StreamingResponse(events(), media_type='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
        tokens = []
        async for tokens, done in request.app.state.scheduler.results(job, request):
            pass
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        choice = dict(index=0, finish_reason=reason(tokens))
        choice.update({'message': {'role': 'assistant', 'content': text}} if chat else {'text': text, 'logprobs': None})
        return {**envelope(choice), 'usage': {'prompt_tokens': count, 'completion_tokens': len(tokens), 'total_tokens': count+len(tokens)}}

    @app.post('/v1/completions')
    async def completions(body: Completion, request: Request):
        return await execute(body, request, False)

    @app.post('/v1/chat/completions')
    async def chat_completions(body: ChatCompletion, request: Request):
        return await execute(body, request, True)
