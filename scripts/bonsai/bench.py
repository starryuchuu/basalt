#!/usr/bin/env python3
"""Self-contained regression & performance benchmark suite for Ternary-Bonsai-2.5-27B (PTQ1_0).

Usage:
    python scripts/bonsai/bench.py             # Quick suite (~40s): parity + tg128 + pp512 + pp2048
    python scripts/bonsai/bench.py --long      # Also runs 16.5K, 35K, and 65K far_kv Agent benchmarks
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXE = ".exe" if os.name == "nt" else ""
BIN = ROOT / "bin" / f"basalt{EXE}"
PARITY_BIN = ROOT / "build" / f"ptq1_0_parity{EXE}"
DEFAULT_MODEL = ROOT / "models" / "Ternary-Bonsai-2.5-27B-PTQ1_0.basalt"

sys.path.insert(0, str(ROOT / "tools"))
from model_file import ModelFile  # noqa: E402


def load_vocab(model_path: pathlib.Path) -> dict[str, int]:
    mf = ModelFile(str(model_path))
    return json.loads(mf.read("tokenizer/vocab.json"))


def tok_seq(vocab: dict[str, int], pieces: list[str]) -> list[str]:
    return [str(vocab[p]) for p in pieces]


def run_basalt(model: pathlib.Path, args: list[str], extra_env: dict[str, str] | None = None):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = [str(BIN), "--model", str(model)] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    toks, gen_lines = [], []
    for line in (p.stdout + "\n" + p.stderr).splitlines():
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif ("basalt generate:" in line and "sampling " not in line) or "error:" in line:
            gen_lines.append(line.strip())
    return p.returncode, toks, gen_lines


def parse_metrics(lines: list[str]) -> dict[str, float]:
    out = {}
    joined = " | ".join(lines)
    m = re.search(r"batched prefill (\d+) tokens in (\d+) ms", joined)
    if m:
        out["pp_tok"] = int(m.group(1))
        out["pp_ms"] = int(m.group(2))
        out["pp_tps"] = out["pp_tok"] * 1000.0 / max(1, out["pp_ms"])
    m = re.search(r"prompt \d+ ms, (\d+) tokens in (\d+) ms", joined)
    if m:
        out["tg_tok"] = int(m.group(1))
        out["tg_ms"] = int(m.group(2))
        out["tg_tps"] = out["tg_tok"] * 1000.0 / max(1, out["tg_ms"])
    m = re.search(r"draft ([\d.]+) ms, verify ([\d.]+) ms per window", joined)
    if m:
        out["draft_ms"] = float(m.group(1))
        out["verify_ms"] = float(m.group(2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    ap.add_argument("--long", action="store_true", help="Include 16.5K / 35K / 65K far_kv Agent benchmarks")
    ap.add_argument("--skip-parity", action="store_true", help="Skip ptq1_0_parity.exe kernel unit test")
    args = ap.parse_args()

    if not BIN.exists():
        print(f"[ERROR] Missing {BIN}. Build first with scripts/bonsai/build.cmd", file=sys.stderr)
        return 1
    if not args.model.exists():
        print(f"[ERROR] Missing model {args.model}", file=sys.stderr)
        return 1

    ok = True
    if not args.skip_parity and PARITY_BIN.exists():
        print("=== 0. KERNEL UNIT TEST (ptq1_0_parity) ===", flush=True)
        p = subprocess.run([str(PARITY_BIN)], capture_output=True, text=True)
        for line in p.stdout.splitlines():
            if any(k in line for k in ("[PASS]", "[BENCH]", "ALL PTQ1_0", "GPU:")):
                print(" ", line, flush=True)
        if p.returncode != 0:
            print("[FAIL] ptq1_0_parity exited with", p.returncode, file=sys.stderr)
            return 1

    vocab = load_vocab(args.model)
    q_code = tok_seq(vocab, [
        "<|im_start|>", "user", "\u010a",
        "Write", "\u0120a", "\u0120Python", "\u0120function", "\u0120to", "\u0120compute", "\u0120the",
        "\u0120Fibonacci", "\u0120sequence", "\u0120and", "\u0120explain", "\u0120its", "\u0120time",
        "\u0120complexity", ".", "<|im_end|>", "\u010a",
        "<|im_start|>", "assistant", "\u010a", "<think>", "\u010a", "</think>", "\u010a", "\u010a",
    ])
    q_prose = tok_seq(vocab, [
        "<|im_start|>", "user", "\u010a",
        "Write", "\u0120a", "\u0120short", "\u0120story", "\u0120about",
        "\u0120a", "\u0120lonely", "\u0120tower", "\u0120on", "\u0120an", "\u0120ice", "\u0120planet", ".", "<|im_end|>", "\u010a",
        "<|im_start|>", "assistant", "\u010a", "<think>", "\u010a", "</think>", "\u010a", "\u010a",
    ])
    # "请用中文简要介绍量子计算的基本原理。" (verifies adaptive CJK MTP head + bitwise parity)
    q_zh = tok_seq(vocab, [
        "<|im_start|>", "user", "\u010a",
        "\xe8\xaf\xb7\xe7\u0136\xa8", "\xe4\xb8\u0143\xe6\u0138\u0129",
        "\xe7\xae\u0122\xe8\xa6\u0123", "\xe4\xbb\u012d\xe7\xbb\u012f",
        "\xe9\u0129\u0131\xe5\u0143\u0132", "\xe8\xae\xa1\xe7\xae\u0139",
        "\xe7\u013c\u0126\xe5\u0141\xba\xe6\u013e\xac", "\xe5\u0130\u0141\xe7\u0132\u0128",
        "\xe3\u0122\u0124", "<|im_end|>", "\u010a",
        "<|im_start|>", "assistant", "\u010a", "<think>", "\u010a", "</think>", "\u010a\u010a",
    ])
    filler_phrase = tok_seq(vocab, [
        "The", "\u0120engine", "\u0120processes", "\u0120long", "\u0120context", "\u0120windows",
        "\u0120with", "\u0120fast", "\u0120weights", "\u0120and", "\u0120memory", "\u0120cache", ".", "\u010a",
    ])

    # Warmup
    run_basalt(args.model, ["--max-context", "4096", "--kv", "nvfp4", "--spec", "0",
                            "--tokens", ",".join(q_code), "--max-new", "8", "--greedy"])

    print("\n=== 1. DECODE tg128 & BITWISE PARITY (4K VRAM) ===", flush=True)
    refs: dict[str, list[int]] = {}
    for key, label, prompt, spec in [
        ("code", "tg128 spec=0 (code)", q_code, 0),
        ("code", "tg128 spec=4 adapt (code)", q_code, 4),
        ("prose", "tg128 spec=0 (prose)", q_prose, 0),
        ("prose", "tg128 spec=4 adapt (prose)", q_prose, 4),
        ("zh", "tg128 spec=0 (zh)", q_zh, 0),
        ("zh", "tg128 spec=4 adapt (zh)", q_zh, 4),
    ]:
        rc, toks, lines = run_basalt(
            args.model,
            ["--max-context", "4096", "--kv", "nvfp4", "--spec", str(spec),
             "--tokens", ",".join(prompt), "--max-new", "128", "--greedy"],
        )
        m = parse_metrics(lines)
        if key not in refs:
            refs[key], tag = toks, "REF"
        else:
            tag = "BITWISE MATCH" if toks == refs[key] else "DIFF!"
            ok = ok and (toks == refs[key])
        v_str = f", verify {m['verify_ms']:.2f} ms" if "verify_ms" in m else ""
        print(f"  [{label:26s}] rc={rc} {m.get('tg_ms', 0):4.0f} ms ({m.get('tg_tps', 0):5.1f} tok/s{v_str}) | {tag}", flush=True)
        ok = ok and (rc == 0)

    print("\n=== 2. PREFILL (pp512, pp2048) ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for length, label in ((512, "pp512"), (2048, "pp2048")):
            toks_in = (filler_phrase * (length // len(filler_phrase) + 1))[:length]
            pfile = tdp / f"{label}.txt"
            pfile.write_text(",".join(toks_in), encoding="utf-8")
            rc, _, lines = run_basalt(
                args.model,
                ["--max-context", "4096", "--kv", "nvfp4", "--spec", "0",
                 "--tokens-file", str(pfile), "--max-new", "4", "--greedy"],
            )
            m = parse_metrics(lines)
            print(f"  [{label:26s}] rc={rc} {m.get('pp_ms', 0):4.0f} ms ({m.get('pp_tps', 0):6.1f} tok/s)", flush=True)
            ok = ok and (rc == 0)

        if args.long:
            print("\n=== 3. 128K AGENT LONG-CONTEXT (nvfp4, kv-resident=32768) ===", flush=True)
            for length, spec, label in [
                (16500, 4, "16.5K VRAM+Ring spec=4"),
                (35000, 4, "35K far_kv spec=4"),
                (65500, 5, "65K deep far_kv spec=5"),
            ]:
                body = (filler_phrase * (length // len(filler_phrase) + 1))[:length] + q_code
                pfile = tdp / f"long_{length}.txt"
                pfile.write_text(",".join(body), encoding="utf-8")
                rc, _, lines = run_basalt(
                    args.model,
                    ["--max-context", "131072", "--kv", "nvfp4", "--kv-resident", "32768",
                     "--spec", str(spec), "--tokens-file", str(pfile), "--max-new", "128", "--greedy"],
                )
                m = parse_metrics(lines)
                v_str = f", verify {m['verify_ms']:.2f} ms" if "verify_ms" in m else ""
                print(
                    f"  [{label:26s}] rc={rc} pp={m.get('pp_ms', 0):6.0f} ms ({m.get('pp_tps', 0):5.1f} tok/s)"
                    f" | tg={m.get('tg_ms', 0):4.0f} ms ({m.get('tg_tps', 0):5.1f} tok/s{v_str})",
                    flush=True,
                )
                ok = ok and (rc == 0)

    print("\nRESULT:", "ALL PASSED" if ok else "FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
