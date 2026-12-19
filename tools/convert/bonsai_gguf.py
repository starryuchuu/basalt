"""Convert a PrismML Ternary-Bonsai-2.5-27B PTQ1_0 GGUF into a self-contained v2 .basalt pack.

- Streams all PTQ1_0 weights (decoder layers, output.weight, token_embd.weight) bit-for-bit directly from the GGUF.
- Converts GDN ssm_alpha / ssm_beta from F32 to BF16 (as Basalt's GDN kernels read them).
- Extracts prism.hadamard.sign_values into explicit F32 tensors prism.hadamard.signs.<width>.
- Converts the trailing NextN MTP block (blk.<n_layers>.*) into mtp.* with NVFP4_PLANES so --spec runs natively on Blackwell FP4 tensor/window kernels and frees ~210 MiB VRAM.
- Extracts tokenizer/* sections (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelWriter, TENSOR_ALIGN  # noqa: E402
from pack_vision import vision_sections  # noqa: E402
import checkpoint_qwen35 as CQ35  # noqa: E402


MTP_SUFFIX_RENAME = {
    "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
    "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
    "nextn.shared_head_norm.weight": "mtp.norm.weight",
    "nextn.eh_proj.weight": "mtp.fc.weight",
    "attn_norm.weight": "mtp.attn_norm.weight",
    "post_attention_norm.weight": "mtp.post_attention_norm.weight",
    "attn_q_norm.weight": "mtp.attn_q_norm.weight",
    "attn_k_norm.weight": "mtp.attn_k_norm.weight",
    "attn_q.weight": "mtp.attn_q.weight",
    "attn_k.weight": "mtp.attn_k.weight",
    "attn_v.weight": "mtp.attn_v.weight",
    "attn_output.weight": "mtp.attn_output.weight",
    "ffn_gate.weight": "mtp.ffn_gate.weight",
    "ffn_up.weight": "mtp.ffn_up.weight",
    "ffn_down.weight": "mtp.ffn_down.weight",
}

QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def f32_to_bf16_bytes(raw: np.ndarray) -> bytes:
    u = np.ascontiguousarray(raw.view("<u4")).copy()
    u += np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype("<u2").tobytes()


def q4_0_to_f32_rows(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Dequantize GGUF Q4_0 matrix [rows, cols] -> float32 [rows, cols]."""
    blk = raw.reshape(rows, cols // 32, 18)
    d = blk[:, :, :2].copy().view("<f2").astype(np.float32)
    qs = blk[:, :, 2:]
    lo = ((qs & np.uint8(0x0F)).astype(np.int8) - np.int8(8)).astype(np.float32)
    hi = ((qs >> np.uint8(4)).astype(np.int8) - np.int8(8)).astype(np.float32)
    return np.concatenate([lo, hi], axis=-1).reshape(rows, cols // 32, 32) * d


def q4_0_to_nvfp4_planes(raw: np.ndarray, rows: int, cols: int) -> tuple[bytes, np.float32]:
    """Quantize GGUF Q4_0 [rows, cols] -> Basalt NVFP4_PLANES bytes + FP32 tensor scale (using LSE scale search)."""
    assert rows % 128 == 0 and cols % 64 == 0, f"NVFP4_PLANES requires rows%128==0 and cols%64==0, got {rows}x{cols}"
    row_bytes = (cols // 32) * 18
    step = 512
    amax = 0.0
    for r0 in range(0, rows, step):
        nr = min(step, rows - r0)
        x = q4_0_to_f32_rows(raw[r0 * row_bytes:(r0 + nr) * row_bytes], nr, cols).reshape(nr, cols)
        m = float(np.abs(x).max())
        if m > amax:
            amax = m
    gs = CQ35.fp4q_global(amax)
    code_parts = []
    sc_parts = []
    for r0 in range(0, rows, step):
        nr = min(step, rows - r0)
        x = q4_0_to_f32_rows(raw[r0 * row_bytes:(r0 + nr) * row_bytes], nr, cols).reshape(nr, cols)
        codes, sc = CQ35.fp4q_rows(x, gs)
        code_parts.append(codes.tobytes())
        sc_parts.append(sc)
    sc_all = np.concatenate(sc_parts, axis=0)
    planes = b"".join(code_parts) + CQ35.nvfp4_scale_tiles(sc_all).tobytes()
    return planes, gs


def write_tokenizer_sections(md: dict, w: ModelWriter) -> None:
    tokens = md["tokenizer.ggml.tokens"]
    merges = md["tokenizer.ggml.merges"]
    token_types = md.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    pre = md.get("tokenizer.ggml.pre", "qwen35")
    ids = {t: i for i, t in enumerate(tokens)}
    special_ids = {}
    for key, label in (
        ("tokenizer.ggml.bos_token_id", "bos"),
        ("tokenizer.ggml.eos_token_id", "eos"),
        ("tokenizer.ggml.padding_token_id", "pad"),
    ):
        if key in md:
            special_ids[label] = int(md[key])
    cfg = {
        "model": "gpt2",
        "pre": pre,
        "vocab_size": len(tokens),
        "n_merges": len(merges),
        "special_ids": special_ids,
        "add_bos_token": bool(md.get("tokenizer.ggml.add_bos_token", False)),
        "pre_pattern": QWEN35_PATTERN,
        "pre_pattern_source": "llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35)",
    }
    w.add_bytes("tokenizer/vocab.json", json.dumps(ids, ensure_ascii=False).encode("utf-8"))
    w.add_bytes("tokenizer/merges.txt", ("\n".join(merges)).encode("utf-8"))
    w.add_bytes("tokenizer/token_type.json", json.dumps(token_types).encode("utf-8"))
    w.add_bytes("tokenizer/tokenizer.json", json.dumps(cfg, ensure_ascii=False, indent=1).encode("utf-8"))
    tpl = md.get("tokenizer.chat_template")
    if tpl:
        w.add_bytes("tokenizer/chat_template.jinja", tpl.encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Ternary-Bonsai PTQ1_0 GGUF to .basalt v2 pack")
    ap.add_argument("gguf_pos", nargs="?", help="Source Ternary-Bonsai PTQ1_0 .gguf (positional alias for --gguf)")
    ap.add_argument("--gguf", help="Source Ternary-Bonsai-2.5-27B-PTQ1_0*.gguf")
    ap.add_argument("-o", "--out", required=True, help="Output .basalt path")
    ap.add_argument("--mmproj", help="Optional vision projector mmproj*.gguf to bundle for --vision")
    ap.add_argument("--no-mtp", action="store_true", help="Omit trailing NextN MTP layer")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output")
    args = ap.parse_args()
    gguf_arg = args.gguf or args.gguf_pos
    if not gguf_arg:
        ap.error("source GGUF path is required (pass --gguf PATH or positional PATH)")

    t0 = time.time()
    src = pathlib.Path(gguf_arg)
    out = pathlib.Path(args.out)
    mmproj = pathlib.Path(args.mmproj) if args.mmproj else None
    if mmproj is not None and not mmproj.exists():
        print(f"error: mmproj not found: {mmproj}", file=sys.stderr)
        return 1
    if out.exists() and not args.force:
        print(f"error: {out} exists (pass --force to overwrite)", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Parsing GGUF header: {src}", flush=True)
    gg = GGUFFile(src)
    md = gg.metadata
    n_nextn = int(md.get("qwen35.nextn_predict_layers", 0))
    n_blocks_all = int(md["qwen35.block_count"])
    n_layers = n_blocks_all - n_nextn
    print(f"Architecture: {md.get('general.architecture')}, layers={n_layers}, mtp={n_nextn}, tensors={len(gg.tensors)}", flush=True)

    mm = np.memmap(src, dtype=np.uint8, mode="r")

    parts = []
    tensor_meta = []  # (name, type_name, type_id, shape, nbytes)

    # 1. Pack PrismML Hadamard sign vectors as F32 tensors
    sign_widths = [int(x) for x in md.get("prism.hadamard.sign_widths", [])]
    sign_values = md.get("prism.hadamard.sign_values", [])
    pos = 0
    for width in sign_widths:
        vec = np.asarray(sign_values[pos:pos + width], dtype=np.float32)
        pos += width
        raw = np.ascontiguousarray(vec, dtype="<f4").tobytes()
        name = f"prism.hadamard.signs.{width}"
        parts.append(raw)
        tensor_meta.append((name, "F32", 0, [width], len(raw)))
    print(f"Packed {len(sign_widths)} Hadamard sign tensors: {sign_widths}", flush=True)

    # 2. Pack all model tensors (zero-copy stream for PTQ1_0 & unchanged F32)
    src_str = str(src)
    mtp_prefix = f"blk.{n_layers}." if n_nextn >= 1 else None
    for t in gg.tensors:
        nbytes = t.expected_bytes()
        if nbytes is None:
            raise ValueError(f"Unsupported tensor type {t.type_name} ({t.type_id}) for {t.name}")
        abs_off = gg.data_start + t.offset

        if mtp_prefix is not None and t.name.startswith(mtp_prefix):
            if args.no_mtp:
                continue
            dst_name = MTP_SUFFIX_RENAME.get(t.name[len(mtp_prefix):])
            if dst_name is None:
                raise ValueError(f"Unmapped MTP tensor: {t.name}")
            if t.type_name == "Q4_0":
                cols, rows = int(t.shape[0]), int(t.shape[1])
                raw, gs = q4_0_to_nvfp4_planes(mm[abs_off:abs_off + nbytes], rows, cols)
                parts.append(raw)
                tensor_meta.append((dst_name, "NVFP4_PLANES", 45, list(t.shape), len(raw)))
                scale_name = dst_name[:-len(".weight")] + ".scale"
                scale_raw = np.array([gs], dtype="<f4").tobytes()
                parts.append(scale_raw)
                tensor_meta.append((scale_name, "F32", 0, [1], len(scale_raw)))
                print(f"  MTP {dst_name} [{rows}x{cols}] Q4_0 -> NVFP4_PLANES ({len(raw) / (1 << 20):.1f} MiB, gs={float(gs):.6g})", flush=True)
            else:
                parts.append((src_str, abs_off, nbytes))
                tensor_meta.append((dst_name, t.type_name, t.type_id, list(t.shape), nbytes))
            continue

        # Convert ssm_alpha / ssm_beta F32 -> BF16 (as Basalt's GDN kernels expect)
        if (t.name.endswith(".ssm_alpha.weight") or t.name.endswith(".ssm_beta.weight")) and t.type_name == "F32":
            raw = f32_to_bf16_bytes(mm[abs_off:abs_off + nbytes])
            parts.append(raw)
            tensor_meta.append((t.name, "BF16", 30, list(t.shape), len(raw)))
            continue

        # Everything else (PTQ1_0, F32 norms/ssm) streams bit-for-bit
        parts.append((src_str, abs_off, nbytes))
        tensor_meta.append((t.name, t.type_name, t.type_id, list(t.shape), nbytes))

    # Build clean gguf_kv for meta (preserve vocab array length for Basalt's describe_meta/geometry)
    kv = {}
    for k, v in md.items():
        if k in ("prism.hadamard.sign_values", "prism.hadamard.weight_names", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
            continue
        if k == "qwen35.block_count":
            kv[k] = n_layers
        elif k == "tokenizer.ggml.tokens":
            # Basalt Json::parse keeps count of full array; include tokens list (or compact strings)
            kv[k] = v
        else:
            kv[k] = v

    tmp_out = out.with_suffix(".basalt.partial")
    if tmp_out.exists():
        tmp_out.unlink()

    print(f"Writing .basalt pack to {out} ({len(parts)} tensors)...", flush=True)
    w = ModelWriter(str(tmp_out), exclusive=False)
    try:
        write_tokenizer_sections(md, w)
        if mmproj is not None:
            vsecs = vision_sections(str(mmproj), [str(src)])
            for sec_name, sec_bytes, sec_path, sec_off, sec_size in vsecs:
                if sec_bytes is not None:
                    w.add_bytes(sec_name, sec_bytes)
                else:
                    w.add_file(sec_name, sec_path, sec_off, sec_size)
            print(f"Bundled vision tower: {mmproj.name} ({mmproj.stat().st_size / (1 << 20):.1f} MiB)", flush=True)
        offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
        tens_dict = {}
        for (name, tname, tid, shape, nb), off in zip(tensor_meta, offs):
            tens_dict[name] = {
                "type": tname,
                "type_id": tid,
                "shape": shape,
                "bytes": nb,
                "offset": off,
            }
        sources = [{"path": src.name, "size": src.stat().st_size}]
        if mmproj is not None:
            sources.append({"path": mmproj.name, "size": mmproj.stat().st_size})
        meta = {
            "format": "basalt",
            "version": 2,
            "name": str(md.get("general.name", "Ternary-Bonsai-2.5-27B")) + " PTQ1_0",
            "arch": "qwen35",
            "converter": {"tool": "tools/convert/bonsai_gguf.py"},
            "sources": sources,
            "gguf_kv": kv,
            "tensors": tens_dict,
            "license": {"name": "Apache License 2.0"},
            "mtp": {"layers": 0 if args.no_mtp else n_nextn,
                    "source": f"GGUF blk.{n_layers} Q4_0 -> NVFP4_PLANES (LSE scale search)"},
        }
        if mmproj is not None:
            meta["vision"] = {"mmproj": mmproj.name}
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
    except BaseException:
        try:
            w.f.close()
        except OSError:
            pass
        if tmp_out.exists():
            tmp_out.unlink()
        raise

    os.replace(tmp_out, out)
    dt = time.time() - t0
    print(f"Done: {out} ({out.stat().st_size / (1 << 30):.3f} GiB) in {dt:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
