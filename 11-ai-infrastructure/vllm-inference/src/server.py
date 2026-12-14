#!/usr/bin/env python3
"""Bounded-memory local Qwen inference with an OpenAI-shaped chat endpoint."""
import argparse
import json
import threading
import time
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--run-dir", required=True)
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8765)
args, _ = parser.parse_known_args()

# The guard script pins CUDA_VISIBLE_DEVICES to physical GPU 1 (RTX 3090).
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable; refusing to silently run on CPU")
torch.cuda.set_per_process_memory_fraction(0.15, 0)  # 3.6 GiB hard allocator ceiling on 24 GiB.
torch.cuda.init()
device = torch.device("cuda:0")
load_started = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.float16, local_files_only=True,
).to(device).eval()
load_seconds = time.perf_counter() - load_started
model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
torch.cuda.reset_peak_memory_stats(0)
lock = threading.Lock()
app = FastAPI(title="Qwen GPU Inference API", version="1.0")


def prompt_for(messages: list[dict[str, Any]]) -> str:
    if not messages:
        raise HTTPException(400, "messages must not be empty")
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "device": torch.cuda.get_device_name(0),
            "load_seconds": load_seconds, "parameter_bytes": model_bytes,
            "allocated_bytes": torch.cuda.memory_allocated(0),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}


@app.get("/v1/models")
def models() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": "Qwen2.5-0.5B-Instruct", "object": "model"}]}


@app.post("/v1/chat/completions")
def chat_completions(body: dict[str, Any]):
    try:
        prompt = prompt_for(body.get("messages", []))
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(400, str(exc))
    max_tokens = int(body.get("max_tokens", 16))
    if not 1 <= max_tokens <= 32:
        raise HTTPException(400, "max_tokens must be between 1 and 32")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    if body.get("stream", False):
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True,
                                         skip_special_tokens=True, timeout=90.0)
        kwargs = dict(**inputs, streamer=streamer, do_sample=False,
                      max_new_tokens=max_tokens, pad_token_id=tokenizer.eos_token_id)
        state: dict[str, int] = {}
        def stream_events():
            def generate():
                with lock, torch.inference_mode():
                    output = model.generate(**kwargs)
                    state["completion_tokens"] = int(output.shape[1] - inputs["input_ids"].shape[1])
                    torch.cuda.synchronize()
            worker = threading.Thread(target=generate, daemon=True)
            worker.start()
            for text in streamer:
                if text:
                    data = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": text}}]}
                    yield "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"
            worker.join(timeout=90.0)
            usage = {"object": "chat.completion.chunk", "choices": [],
                     "usage": {"completion_tokens": state.get("completion_tokens", 0)}}
            yield "data: " + json.dumps(usage) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(stream_events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    with lock, torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens,
                                pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize()
    generated = output[0, inputs["input_ids"].shape[1]:]
    content = tokenizer.decode(generated, skip_special_tokens=True)
    return {"id": "chatcmpl-local-demo", "object": "chat.completion", "model": "Qwen2.5-0.5B-Instruct",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": int(inputs["input_ids"].shape[1]),
                      "completion_tokens": int(generated.shape[0]),
                      "total_tokens": int(output.shape[1])}}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
