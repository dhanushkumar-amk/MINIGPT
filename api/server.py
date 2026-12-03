"""FastAPI application for MiniGPT generation and tokenization."""

from __future__ import annotations

import json
import asyncio
import time
import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from api.production import AccessMiddleware, Telemetry
from api.server_types import ChatMessage
from api.openai_compat import install as install_openai
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from fastapi.middleware.cors import CORSMiddleware

from data.techqa_retrieval import TechQARetriever
from data.technical_retrieval import TechnicalRetriever
from inference.scheduler import Scheduler, QueueFull
from inference.runtime import configure_inference
from inference.generation import generate_tokens
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=100_000)
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    top_k: int | None = Field(default=None, ge=1)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0, le=5.0)
    seed: int | None = None
    use_techqa_retrieval: bool = False
    use_technical_retrieval: bool = False


class ChatRequest(GenerationRequest):
    prompt: str = Field(default="", max_length=100_000)
    messages: list[ChatMessage] = Field(min_length=1, max_length=128)


class TokenizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=100_000)
    add_bos: bool = False
    add_eos: bool = False


def _load_weights(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch versions before weights_only.
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint {path} must contain a mapping")
    if "model_state_dict" in payload:
        return payload
    # SFT LoRA artifacts wrap the adapter and identify the base checkpoint.
    if "adapter_state_dict" in payload:
        raise ValueError("LoRA adapter checkpoints require a merged/full model checkpoint for serving")
    raise ValueError(f"Checkpoint {path} does not contain model_state_dict")


def create_app(
    *,
    checkpoint_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    model_config_path: str | Path | None = None,
    device_name: str = "auto",
    max_context_tokens: int | None = None,
    max_generation_tokens: int = 512,
    precision: str = "fp32",
    quantization: int | None = None,
    max_concurrent_requests: int = 4,
    queue_capacity: int = 32,
    api_keys: list[str] | None = None,
    requests_per_minute: int | None = None,
) -> FastAPI:
    """Create an app; model files are loaded once in its startup lifespan."""

    telemetry = Telemetry()
    keys = api_keys if api_keys is not None else [key.strip() for key in os.getenv('MINIGPT_API_KEYS', '').split(',') if key.strip()]
    rate = requests_per_minute if requests_per_minute is not None else int(os.getenv('MINIGPT_REQUESTS_PER_MINUTE', '60'))
    if rate < 0:
        raise ValueError('requests_per_minute cannot be negative')
    checkpoint_setting = checkpoint_path or "MINIGPT_CHECKPOINT"
    tokenizer_setting = tokenizer_path or "MINIGPT_TOKENIZER"
    config_setting = model_config_path or "MINIGPT_MODEL_CONFIG"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        checkpoint_value = str(checkpoint_setting)
        tokenizer_value = str(tokenizer_setting)
        config_value = str(config_setting)
        if checkpoint_value == "MINIGPT_CHECKPOINT" or tokenizer_value == "MINIGPT_TOKENIZER" or config_value == "MINIGPT_MODEL_CONFIG":
            import os

            checkpoint_value = str(checkpoint_path or os.getenv("MINIGPT_CHECKPOINT", ""))
            tokenizer_value = str(tokenizer_path or os.getenv("MINIGPT_TOKENIZER", ""))
            config_value = str(model_config_path or os.getenv("MINIGPT_MODEL_CONFIG", "configs/medium.yaml"))
        if not checkpoint_value or not tokenizer_value:
            raise RuntimeError("Set MINIGPT_CHECKPOINT and MINIGPT_TOKENIZER or pass their paths to create_app")

        config = GPTConfig.from_yaml(config_value)
        tokenizer = BytePairTokenizer.load(tokenizer_value)
        if tokenizer.vocab_size != config.vocab_size:
            raise RuntimeError("tokenizer vocabulary size does not match model configuration")
        checkpoint = _load_weights(Path(checkpoint_value))
        saved_config = checkpoint.get("model_config")
        if saved_config is not None and not config.matches_saved_dict(saved_config):
            raise RuntimeError("checkpoint model configuration does not match the selected model config")
        model = GPTModel(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        resolved_device = device_name
        if resolved_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        if resolved_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        model.to(resolved_device).eval()
        model = configure_inference(model, precision, quantization)
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be positive")
        app.state.scheduler = Scheduler(model, queue_capacity, max_concurrent_requests)
        app.state.scheduler.token_counter = telemetry.tokens
        await app.state.scheduler.start()
        app.state.model = model
        app.state.config = config
        app.state.tokenizer = tokenizer
        app.state.device = resolved_device
        app.state.checkpoint = checkpoint_value
        app.state.model_info = checkpoint.get("extra", {})
        import os

        techqa_path = Path(os.getenv("MINIGPT_TECHQA_PATH", "data/raw/techqa/train.json"))
        app.state.techqa_retriever = (
            TechQARetriever.load(techqa_path) if techqa_path.is_file() else None
        )
        catalog_path = Path(os.getenv('MINIGPT_TECHNICAL_CATALOG', 'data/technical_catalog.json'))
        app.state.technical_retriever = TechnicalRetriever.load(catalog_path) if catalog_path.is_file() else None
        app.state.max_context_tokens = min(max_context_tokens or config.context_length, config.context_length)
        app.state.max_generation_tokens = max_generation_tokens
        try:
            yield
        finally:
            await app.state.scheduler.close()
            del app.state.model

    app = FastAPI(title="MiniGPT API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(AccessMiddleware, telemetry=telemetry, keys=keys, requests_per_minute=rate)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        detail = exc.detail
        message = detail.get('message', str(detail)) if isinstance(detail, dict) else str(detail)
        code = detail.get('code', 'http_error') if isinstance(detail, dict) else 'http_error'
        return JSONResponse({'error': {'message': message, 'type': 'invalid_request_error', 'code': code, 'param': None}}, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        logging.getLogger(__name__).error('Unhandled API error', exc_info=exc)
        return JSONResponse({'error': {'message': 'Internal server error', 'type': 'server_error', 'code': 'internal_error', 'param': None}}, status_code=500)

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> Any:
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "invalid_request", "type": "invalid_request_error", "message": str(exc), "param": None}},
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "request_validation_error",
                    "type": "invalid_request_error",
                    "param": None,
                    "message": "Request fields failed validation",
                    "issues": [
                        {"location": list(issue["loc"]), "message": issue["msg"], "type": issue["type"]}
                        for issue in exc.errors()
                    ],
                }
            },
        )

    def runtime(request: Request) -> tuple[GPTModel, BytePairTokenizer]:
        if not hasattr(request.app.state, "model"):
            raise HTTPException(status_code=503, detail={"code": "model_not_loaded", "message": "Model is not ready"})
        return request.app.state.model, request.app.state.tokenizer

    def prepare_ids(request: Request, text: str) -> tuple[GPTModel, BytePairTokenizer, torch.Tensor, int]:
        model, tokenizer = runtime(request)
        ids = tokenizer.encode(text)
        if not ids:
            ids = [tokenizer.special_to_id["<bos>"]]
        limit = request.app.state.max_context_tokens
        if len(ids) > limit:
            raise HTTPException(status_code=413, detail={
                "code": "context_limit_exceeded",
                "message": f"Prompt has {len(ids)} tokens; limit is {limit}",
                "prompt_tokens": len(ids), "context_limit": limit,
            })
        return model, tokenizer, torch.tensor([ids], dtype=torch.long, device=request.app.state.device), len(ids)

    def generation_options(request: Request, body: GenerationRequest) -> dict[str, Any]:
        if body.max_new_tokens > request.app.state.max_generation_tokens:
            raise HTTPException(status_code=422, detail={
                "code": "generation_limit_exceeded",
                "message": f"max_new_tokens must be at most {request.app.state.max_generation_tokens}",
                "generation_limit": request.app.state.max_generation_tokens,
            })
        generator = None
        if body.seed is not None:
            generator = torch.Generator(device=request.app.state.device).manual_seed(body.seed)
        return {
            "max_new_tokens": body.max_new_tokens,
            "eos_token_id": request.app.state.tokenizer.special_to_id.get("<eos>"),
            "temperature": body.temperature,
            "top_k": body.top_k,
            "top_p": body.top_p,
            "repetition_penalty": body.repetition_penalty,
            "generator": generator,
            "use_cache": True,
        }

    def submit(request, ids, options):
        if ids.shape[1] >= request.app.state.config.context_length:
            raise HTTPException(status_code=422, detail="Prompt must leave room for generation")
        try:
            return request.app.state.scheduler.submit(ids, options)
        except QueueFull:
            raise HTTPException(status_code=429, detail="Inference queue is full", headers={"Retry-After": "1"})

    async def complete(request, ids, options):
        job = submit(request, ids, options)
        tokens = []
        async for tokens, done in request.app.state.scheduler.results(job, request):
            pass
        return torch.cat((ids, torch.tensor([tokens], dtype=torch.long, device=ids.device)), 1)

    @app.get('/health/live')
    async def live():
        return {'status': 'alive'}

    @app.get('/health')
    @app.get('/health/ready')
    async def ready(request: Request):
        scheduler = getattr(request.app.state, 'scheduler', None)
        healthy = hasattr(request.app.state, 'model') and scheduler is not None and scheduler.task is not None and not scheduler.task.done() and not scheduler.closed
        return JSONResponse({'status': 'ready' if healthy else 'not_ready', 'model_loaded': hasattr(request.app.state, 'model')}, status_code=200 if healthy else 503)

    @app.get('/metrics')
    async def metrics():
        return Response(generate_latest(telemetry.registry), media_type=CONTENT_TYPE_LATEST)

    def technical_lookup(request, query):
        retriever = request.app.state.technical_retriever
        if retriever is None:
            raise HTTPException(503, detail='Technical answer catalog is unavailable')
        return retriever.search(query)

    @app.get("/model")
    async def model_info(request: Request) -> dict[str, Any]:
        model, _ = runtime(request)
        return {
            "name": request.app.state.config.name,
            "parameters": model.count_parameters(),
            "config": request.app.state.config.to_dict(),
            "context_length": request.app.state.config.context_length,
            "max_context_tokens": request.app.state.max_context_tokens,
            "max_generation_tokens": request.app.state.max_generation_tokens,
            "device": request.app.state.device,
            "checkpoint": request.app.state.checkpoint,
            "checkpoint_metadata": request.app.state.model_info,
            "techqa_retrieval_available": request.app.state.techqa_retriever is not None,
            "technical_retrieval_available": request.app.state.technical_retriever is not None,
        }

    @app.get("/dashboard/data")
    async def dashboard_data() -> dict[str, Any]:
        """Read the project's saved evaluation reports for the frontend dashboards."""
        root = Path("evaluation/results")
        files = {
            "runs": "run_comparison.json",
            "language_model": "lm_metrics.json",
            "benchmarks": "performance_benchmark.json",
            "generation": "generation_benchmark.json",
            "quality": "generation_quality.json",
            "tokenizer": "tokenizer_efficiency.json",
            "architecture": "architecture_component_comparison.json",
        }
        payload: dict[str, Any] = {}
        for key, filename in files.items():
            path = root / filename
            try:
                payload[key] = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                payload[key] = None
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=500, detail={
                    "code": "invalid_report_json", "message": f"Could not parse {filename}: {exc.msg}"
                }) from exc
        return payload

    @app.post("/tokenize")
    async def tokenize(body: TokenizeRequest, request: Request) -> dict[str, Any]:
        _, tokenizer = runtime(request)
        token_ids = tokenizer.encode(body.text, add_bos=body.add_bos, add_eos=body.add_eos)
        return {
            "token_ids": token_ids,
            "tokens": [tokenizer.decode([token_id]) for token_id in token_ids],
            "token_count": len(token_ids),
        }

    @app.post("/generate")
    async def generate(body: GenerationRequest, request: Request) -> dict[str, Any]:
        model, tokenizer, input_ids, prompt_tokens = prepare_ids(request, body.prompt)
        retriever: TechQARetriever | None = request.app.state.techqa_retriever
        retrieval = (
            retriever.search(_last_user_text(body.prompt))
            if body.use_techqa_retrieval and retriever is not None
            else None
        )
        if body.use_technical_retrieval:
            generation_options(request, body)
            retrieval = technical_lookup(request, _last_user_text(body.prompt))
        if retrieval is not None:
            return {
                "text": retrieval["answer"],
                "retrieval": {"matched": not retrieval.get("abstained", False), **retrieval},
                "metrics": {
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": 0,
                    "retrieved_tokens": len(tokenizer.encode(retrieval["answer"])),
                    "elapsed_seconds": 0.0,
                    "tokens_per_second": 0.0,
                    "finish_reason": "retrieval_abstention" if retrieval.get("abstained", False) else "retrieval",
                },
            }
        options = generation_options(request, body)
        started = time.perf_counter()
        output = await complete(request, input_ids, options)
        elapsed = time.perf_counter() - started
        new_ids = output[0, prompt_tokens:].tolist()
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        generated_tokens = len(new_ids)
        return {
            "text": text,
            "metrics": {
                "prompt_tokens": prompt_tokens,
                "generated_tokens": generated_tokens,
                "elapsed_seconds": elapsed,
                "tokens_per_second": generated_tokens / elapsed if elapsed else 0.0,
                "finish_reason": "eos" if tokenizer.special_to_id.get("<eos>") in new_ids else ("length" if generated_tokens >= body.max_new_tokens else "context_length"),
            },
        }

    def format_chat(messages: list[ChatMessage]) -> str:
        parts = []
        for message in messages:
            parts.append(f"<{message.role}> {message.content.strip()}")
        parts.append("<assistant>")
        return "\n".join(parts)

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request) -> dict[str, Any]:
        prompt = format_chat(body.messages)
        if body.prompt:
            prompt = body.prompt + "\n" + prompt
        model, tokenizer, input_ids, prompt_tokens = prepare_ids(request, prompt)
        retriever: TechQARetriever | None = request.app.state.techqa_retriever
        retrieval = (
            retriever.search(body.messages[-1].content)
            if body.use_techqa_retrieval and retriever is not None
            else None
        )
        if body.use_technical_retrieval:
            generation_options(request, body)
            retrieval = technical_lookup(request, body.messages[-1].content)
        if retrieval is not None:
            return {
                "role": "assistant",
                "content": retrieval["answer"],
                "retrieval": {"matched": not retrieval.get("abstained", False), **retrieval},
                "metrics": {
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": 0,
                    "retrieved_tokens": len(tokenizer.encode(retrieval["answer"])),
                    "elapsed_seconds": 0.0,
                    "tokens_per_second": 0.0,
                    "finish_reason": "retrieval_abstention" if retrieval.get("abstained", False) else "retrieval",
                },
            }
        options = generation_options(request, body)
        started = time.perf_counter()
        output = await complete(request, input_ids, options)
        elapsed = time.perf_counter() - started
        new_ids = output[0, prompt_tokens:].tolist()
        generated_tokens = len(new_ids)
        return {
            "role": "assistant",
            "content": tokenizer.decode(new_ids, skip_special_tokens=True),
            "metrics": {
                "prompt_tokens": prompt_tokens,
                "generated_tokens": generated_tokens,
                "elapsed_seconds": elapsed,
                "tokens_per_second": generated_tokens / elapsed if elapsed else 0.0,
                "finish_reason": "eos" if tokenizer.special_to_id.get("<eos>") in new_ids else ("length" if generated_tokens >= body.max_new_tokens else "context_length"),
            },
        }

    @app.post("/generate/stream")
    async def stream_generate(body: GenerationRequest, request: Request) -> StreamingResponse:
        model, tokenizer, input_ids, prompt_tokens = prepare_ids(request, body.prompt)
        options = generation_options(request, body)
        retriever: TechQARetriever | None = request.app.state.techqa_retriever
        retrieval = (
            retriever.search(_last_user_text(body.prompt))
            if body.use_techqa_retrieval and retriever is not None
            else None
        )

        if body.use_technical_retrieval:
            retrieval = technical_lookup(request, _last_user_text(body.prompt))

        job = None if retrieval is not None else submit(request, input_ids, options)

        async def events() -> AsyncIterator[str]:
            started = time.perf_counter()
            if retrieval is not None:
                answer = retrieval["answer"]
                yield "data: " + json.dumps(
                    {"text": answer, "retrieval": {"matched": not retrieval.get("abstained", False), **retrieval}},
                    ensure_ascii=False,
                ) + "\n\n"
                elapsed = time.perf_counter() - started
                yield "data: " + json.dumps(
                    {
                        "done": True,
                        "retrieval": {"matched": not retrieval.get("abstained", False), **retrieval},
                        "metrics": {
                            "prompt_tokens": prompt_tokens,
                            "generated_tokens": 0,
                            "retrieved_tokens": len(tokenizer.encode(answer)),
                            "elapsed_seconds": elapsed,
                            "tokens_per_second": 0.0,
                            "finish_reason": "retrieval_abstention" if retrieval.get("abstained", False) else "retrieval",
                        },
                    },
                    ensure_ascii=False,
                ) + "\n\n"
                return
            try:
                async for tokens, done in request.app.state.scheduler.results(job, request):
                    text = tokenizer.decode(tokens, skip_special_tokens=True)
                    elapsed = time.perf_counter() - started
                    finish_reason = None
                    if done:
                        finish_reason = (
                            "eos" if tokens[-1] == tokenizer.special_to_id.get("<eos>")
                            else "length" if len(tokens) >= body.max_new_tokens
                            else "context_length"
                        )
                    yield "data: " + json.dumps({"token_id": tokens[-1], "text": text, "done": done, "metrics": {
                        "prompt_tokens": prompt_tokens, "generated_tokens": len(tokens),
                        "elapsed_seconds": elapsed,
                        "tokens_per_second": len(tokens) / elapsed if elapsed else 0.0,
                        "finish_reason": finish_reason,
                    }}, ensure_ascii=False) + "\n\n"
            except Exception as exc:
                yield "data: " + json.dumps({"error": {"code": "generation_failed", "message": str(exc)}}) + "\n\n"
            finally:
                if job is not None:
                    job.cancelled = True

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def _last_user_text(prompt: str) -> str:
        """Extract the final chat user message from the project's simple prompt format."""
        user_marker = "<user>"
        assistant_marker = "<assistant>"
        start = prompt.rfind(user_marker)
        if start < 0:
            return prompt.strip()
        start += len(user_marker)
        end = prompt.find(assistant_marker, start)
        return prompt[start:end if end >= 0 else None].strip()

    install_openai(app, prepare_ids, generation_options, submit, GenerationRequest)
    return app


app = create_app()
