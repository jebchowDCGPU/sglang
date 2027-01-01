import asyncio
import os
import random
import time
from statistics import geometric_mean, mean

from transformers import AutoTokenizer
from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_requests import (
    RequestFuncInput, async_request_sglang_generate, flush_server_cache,
)

model = "/models/Ling-3.3-flash"
url = os.environ.get("LING_URL", "http://127.0.0.1:30001").rstrip("/")
tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
args = TrafficArgs(temperature=0, cache_report=True)
shapes = [(1024, 1), (1024, 4), (8192, 1), (8192, 4), (32768, 1), (32768, 4)]
cities = "Rome Kyoto Paris Singapore Madrid London Athens Boston Sydney".split()
question = ("Write a detailed travel guide with many full paragraphs about the cities "
            "listed in the notes.\n{notes}\nDescribe each place in detail. "
            "Continue for at least 1500 words.")
template = tokenizer.apply_chat_template(
    [{"role": "user", "content": question}], tokenize=False,
    enable_thinking=False, add_generation_prompt=True,
)

def encode(text):
    return tokenizer.encode(text, add_special_tokens=False)

head, tail = map(encode, template.split("{notes}"))

def request(n, c, i, trial, out):
    rng = random.Random(trial * 100000000 + n * 10000 + c * 100 + i)
    notes = "".join(
        f"{rng.randrange(10000)}: Visit {rng.choice(cities)} for {rng.randrange(2, 9)} days. "
        "Explore architecture, local art, parks and food.\n" for _ in range(n // 16)
    )
    ids = head + encode(notes)[:n - len(head) - len(tail)] + tail
    assert len(ids) == n
    return RequestFuncInput(
        prompt=ids, api_url=url + "/generate", prompt_len=n, output_len=out,
        model=model, lora_name=None, image_data=None, extra_request_body={}, args=args,
    )

async def run():
    results = {shape: [] for shape in shapes}
    for trial in range(5):
        out = 512 if trial else 48
        for n, c in shapes:
            for sample in range(3 if trial and c == 1 else 1):
                batch = [request(n, c, i + sample, trial, out) for i in range(c)]
                flush_server_cache(url, "sglang")
                start = time.perf_counter()
                rows = await asyncio.gather(*(async_request_sglang_generate(r) for r in batch))
                elapsed = time.perf_counter() - start
                for r in rows:
                    assert r.success and r.prompt_len == n and r.cached_tokens == 0, (r.success, r.error, r.prompt_len, r.cached_tokens)
                    assert r.output_len_reported and r.output_len == out
                print(f"  trial={trial} shape=({n},{c}) sample={sample} rate={c*out/elapsed:.2f} ttft={mean(r.ttft for r in rows)*1000:.1f}ms tpot={mean((r.latency-r.ttft)/(out-1) for r in rows)*1000:.2f}ms dec_tps={mean((out-1)/(r.latency-r.ttft) for r in rows):.2f} cached={[r.cached_tokens for r in rows]}", flush=True)
                if trial:
                    results[n, c].append((
                        c * out / elapsed, mean(r.ttft for r in rows) * 1000,
                        mean((r.latency - r.ttft) / (out - 1) for r in rows) * 1000,
                    ))
    print("input concurrency output_tok/s TTFT_ms TPOT_ms total_tok/s/GPU")
    for (n, c), samples in results.items():
        rate, ttft, tpot = map(geometric_mean, zip(*samples))
        print(n, c, rate, ttft, tpot, rate * (n + 512) / (4 * 512))

asyncio.run(run())
