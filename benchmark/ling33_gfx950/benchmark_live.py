import argparse
import concurrent.futures
import hashlib
import json
import statistics
import time
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:30001"


def request(base, path, payload=None, timeout=600):
    req = urllib.request.Request(
        base + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        return raw.decode() if path == "/metrics" else json.loads(raw)


def generate(base, prompt, output_tokens):
    return request(base, "/generate", {
        "text": prompt,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": output_tokens,
            "ignore_eos": True,
        },
        "return_details": True,
    })


def workload(index, phase):
    rows = "\n".join(
        f"Record {row:03d}: deployment checks and routine service notes completed."
        for row in range(20)
    )
    return (
        f"Session {phase}-{index:03d}. Summarize this routine operations log clearly.\n"
        + rows
        + "\nWrite a complete, ordinary English summary with useful detail."
    )


def long_prefix():
    # Same full prompt is reused for cold and warm requests within each benchmark run.
    return (
        "The audit identifier is 736491. Summarize the following operational archive.\n"
        + "\n".join(
            f"Archive entry {index:04d}: deployment, scheduling, and ordinary maintenance records."
            for index in range(1280)
        )
        + "\nFinish with the exact audit identifier and a concise summary of the archive."
    )


def save(path, report):
    target = Path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(target)


def record(response):
    info = response.get("meta_info") or {}
    assert info.get("spec_verify_ct", 0) > 0, response
    first_token = info["first_token_latency"]
    decode_seconds = max(1e-9, info["e2e_latency"] - first_token)
    return {
        "meta_info": info,
        "computed_decode_tokens_per_second": max(0, info["completion_tokens"] - 1) / decode_seconds,
        "computed_mean_intertoken_ms": decode_seconds * 1000 / max(1, info["completion_tokens"] - 1),
    }


def summary(group):
    records = group["requests"]
    infos = [r["meta_info"] for r in records]
    elapsed = group["wall_seconds"]
    return {
        "concurrency": group["concurrency"],
        "request_count": len(records),
        "wall_seconds": elapsed,
        "input_tokens": sum(i["prompt_tokens"] for i in infos),
        "completion_tokens": sum(i["completion_tokens"] for i in infos),
        "completion_tokens_per_second_wall": sum(i["completion_tokens"] for i in infos) / elapsed,
        "mean_e2e_seconds": statistics.mean(i["e2e_latency"] for i in infos),
        "mean_first_token_seconds": statistics.mean(i["first_token_latency"] for i in infos),
        "mean_prefill_seconds": statistics.mean(i["prefill_latency"] for i in infos),
        "max_queue_seconds": max(i["queue_time"] for i in infos),
        "mean_decode_tps_per_request": statistics.mean(r["computed_decode_tokens_per_second"] for r in records),
        "total_spec_verify_calls": sum(i["spec_verify_ct"] for i in infos),
        "total_correct_draft_tokens": sum(i.get("spec_num_correct_drafts", 0) for i in infos),
        "total_proposed_draft_tokens": sum(i.get("spec_num_proposed_drafts", 0) for i in infos),
        "mean_accept_length": statistics.mean(i["spec_accept_length"] for i in infos),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark only the running Ling service; no A/B or restart")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", default="live-performance.json")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--requests-per-group", type=int, default=8)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--prefix-output-tokens", type=int, default=64)
    parser.add_argument("--warm-repeats", type=int, default=2)
    args = parser.parse_args()
    base = args.url.rstrip("/")
    assert all(1 <= value <= 4 for value in args.concurrencies)
    identity = request(base, "/model_info", timeout=30)
    assert identity["model_path"] == "/models/Ling-3.3-flash", identity
    assert identity["has_image_understanding"], identity
    # DSpark and reuse are verified from per-request metadata, not optional schema fields.
    report = {
        "service": "Ling DSpark with radix cache",
        "model_info": identity,
        "synthetic_fixed_length_workload": True,
        "accuracy_benchmark": False,
        "output_tokens": args.output_tokens,
        "concurrency": [],
    }
    benchmark_started = time.perf_counter()
    print(f"Benchmarking {base} without changing the service", flush=True)
    for concurrency in args.concurrencies:
        group = {"concurrency": concurrency, "requests": []}
        save(args.out, report)
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = []
            for index in range(args.requests_per_group):
                prompt = workload(index, f"phase-{concurrency}")
                futures.append(pool.submit(generate, base, prompt, args.output_tokens))
            responses = [future.result() for future in futures]
        group["wall_seconds"] = time.perf_counter() - started
        group["requests"] = [record(response) for response in responses]
        assert all(x["meta_info"]["completion_tokens"] == args.output_tokens for x in group["requests"])
        group["summary"] = summary(group)
        report["concurrency"].append(group)
        save(args.out, report)
        print(json.dumps(group["summary"]), flush=True)
    prompt = long_prefix()
    cold = record(generate(base, prompt, args.prefix_output_tokens))
    warm = [record(generate(base, prompt, args.prefix_output_tokens)) for _ in range(args.warm_repeats)]
    assert cold["meta_info"]["prompt_tokens"] > 8192, cold
    assert all(r["meta_info"]["cached_tokens"] > 0 for r in warm), warm
    report["repeated_prefix"] = {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "cold": cold,
        "warm": warm,
        "cached_tokens": [r["meta_info"]["cached_tokens"] for r in warm],
    }
    report["elapsed_seconds"] = time.perf_counter() - benchmark_started
    save(args.out, report)
    print(json.dumps({
        "status": "passed",
        "prefix_tokens": cold["meta_info"]["prompt_tokens"],
        "cold_e2e_seconds": cold["meta_info"]["e2e_latency"],
        "warm_e2e_seconds": [r["meta_info"]["e2e_latency"] for r in warm],
        "cached_tokens": report["repeated_prefix"]["cached_tokens"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
