#!/usr/bin/env python3
"""Chạy Qwen3.8 Flash-Next (ISTA-DASLab GSQ-RCO IQ3_S) trên MI50 32 GiB và Xeon E5-2686 v4."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import tempfile

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "docs/mi50-flash-next-128k.json"
PYTHON = ROOT / ".venv/bin/python"
DEVICE = Path("/sys/class/drm/card0/device")


def strip_drafter(cfg):
    drop = {"--draft", "--draft-model", "--draft-fallback", "--mtp-draft-vocab", "--draft-conf", "--mtp", "--spec-min-p"}
    args = cfg["args"]
    out = []
    i = 0
    while i < len(args):
        if args[i] in drop:
            i += 2
            continue
        out.append(args[i])
        i += 1
    if "--spec" in out:
        out[out.index("--spec") + 1] = "2"
    cfg["args"] = out
    cfg["drafting"] = "off"


def configure(cfg, vram, ram, context="256k", no_draft=False, uncensored=False):
    # Leave room for the OS, tokenizer, workspaces and other GPU clients.
    if vram < 15.5 or ram < 38:
        raise SystemExit("Cần ít nhất 15,5 GiB VRAM và 38 GiB RAM khả dụng để chạy cấu hình này.")
    if no_draft:
        strip_drafter(cfg)
    else:
        cfg.setdefault("drafting", "manual")
    if uncensored:
        cfg.setdefault("sampling", {})["experimental_speed_projection"] = True
    args = cfg["args"]
    cfg.update(cwd=str(ROOT), backend="hip", gpu=0, model_name="qwen3.8-flash-next")
    ctx_map = {"128k": 135168, "256k": 262144}
    ctx_tokens = ctx_map[context] if context in ctx_map else int(context)
    args[args.index("--max-context") + 1] = str(ctx_tokens)
    if ctx_tokens > 135168:
        args[args.index("--vram-reserve-mib") + 1] = "1024"
        cfg.pop("_comment", None)  # The source profile's measurements apply to 128K.
    if vram >= 30.5 and ram >= 52:
        return "đầy đủ"
    # At 256K let the engine size the expert cache after accounting for the larger KV cache.
    i = args.index("--resident-experts")
    args[i:i+1] = ["--resident-budget-gib", "24"]
    args[args.index("--vram-reserve-mib") + 1] = "2500"
    if ctx_tokens <= 135168 and vram < 17:
        args[args.index("--expert-cache") + 1] = "2980"
    return "giới hạn RAM cho expert ở 24 GiB"


def apply_preset(cfg, opts, environ):
    args = cfg["args"]
    if opts.no_draft:
        environ.pop("STRATA_DF2_GEMM4", None)
    if opts.baseline:
        # server.child_env inherits the launcher environment before applying cfg["env"].
        # Clear the preset overrides first, then apply explicit CLI choices below.
        for name in ("STRATA_MI50_HC_BF16", "STRATA_PREFILL_RING", "STRATA_I8_DEFER",
                     "STRATA_DF2_GEMM4", "STRATA_ROCBLAS_TUNING", "STRATA_SCORES_THREAD",
                     "STRATA_MI50_TRIM_GGUF", "STRATA_PARK_HOST_MEMCPY", "STRATA_PARK_COPY_THREADS"):
            environ.pop(name, None)
    # The 256K preset targets this 32 GiB card with the full resident expert cache.
    # Keep smaller contexts and the constrained memory path on the source profile.
    tuned = (not opts.baseline and args[args.index("--max-context") + 1] == "262144"
             and "--resident-experts" in args)
    if (tuned or opts.prompt_cache_tail) and "--prompt-cache-tail" not in args:
        args.append("--prompt-cache-tail")
    if opts.prefill is not None:
        args[args.index("--prefill") + 1] = str(opts.prefill)
    if tuned:
        # Allow both 256K snapshots to coexist while switching chats.
        # The tokenizer also uses the slot count for its two prompt histories.
        args[args.index("--conversation-cache-mib") + 1] = "10240"
        args.extend(["--conversation-cache-slots", "2"])
        cfg["env"]["STRATA_SCORES_THREAD"] = environ.get("STRATA_SCORES_THREAD", "1")
        cfg["env"]["STRATA_MI50_TRIM_GGUF"] = environ.get("STRATA_MI50_TRIM_GGUF", "1")
        # Streamed KV already lives in host RAM. Keep the snapshot for branch restores.
        cfg["env"]["STRATA_PARK_HOST_MEMCPY"] = environ.get("STRATA_PARK_HOST_MEMCPY", "1")
        cfg["env"]["STRATA_PARK_COPY_THREADS"] = environ.get("STRATA_PARK_COPY_THREADS", "8")
    if tuned or opts.expert_prefetch:
        # Keep the next layer's copies in flight while the current INT8 groups run.
        # The engine accounts for these slots in its temporary expert-cache loan.
        cfg["env"].update(STRATA_PREFILL_RING="320", STRATA_I8_DEFER="1")
    if tuned or opts.hc_bf16:
        cfg["env"]["STRATA_MI50_HC_BF16"] = "1"
    if opts.rocblas_tuning:
        cfg["env"]["STRATA_ROCBLAS_TUNING"] = str(opts.rocblas_tuning.resolve())
    if tuned or opts.expert_mode is not None:
        cfg["env"]["STRATA_EXP_MODE"] = opts.expert_mode or "8"
    if opts.draft_q4 or (tuned and not opts.no_draft):
        cfg["env"]["STRATA_DF2_GEMM4"] = "52"
    if opts.w4s8_auto:
        cfg["env"]["STRATA_MI50_W4S8"] = "auto"
    if opts.fdot2:
        cfg["env"]["STRATA_GFX906_PATTN_FDOT2"] = "1"
    return tuned


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", "-c", "--ctx-size", dest="context", type=str.lower, default="256k",
                        help="256k (262144 token, mặc định), 128k (135168 token), hoặc số token cụ thể")
    parser.add_argument("--check", action="store_true", help="kiểm tra và in cấu hình, không nạp model")
    parser.add_argument("--host", default="127.0.0.1", help="địa chỉ lắng nghe (mặc định 127.0.0.1)")
    parser.add_argument("--baseline", action="store_true",
                        help="bỏ các tối ưu tự bật cho 256K, vẫn giữ các cờ chỉ định riêng")
    parser.add_argument("--port", type=int, default=8080, help="cổng server (mặc định 8080)")
    parser.add_argument("--no-api-key", action="store_true", help="tắt yêu cầu API key khi bind ngoài 127.0.0.1")
    parser.add_argument("--no-draft", action="store_true", help="tắt DFlash2/MTP drafter (chạy speculative prompt-lookup --spec 2)")
    parser.add_argument("--prompt-cache-tail", action="store_true",
                        help="lưu thêm một checkpoint trước chunk cuối để dùng lại khi sửa prompt")
    parser.add_argument("--prefill", type=int, choices=(1024, 2048, 4096),
                        help="số token tối đa mỗi đợt prefill, mặc định theo profile")
    parser.add_argument("--expert-prefetch", action="store_true",
                        help="nạp trước expert vào 320 vị trí VRAM và gom nhóm INT8 khi prefill")
    parser.add_argument("--hc-bf16", action="store_true",
                        help="thử kernel BF16 cho hai phép chiếu hyper-connection khi prefill")
    parser.add_argument("--rocblas-tuning", type=Path, metavar="FILE",
                        help="bảng kernel rocBLAS đã đo trên MI50 với --f32-out")
    parser.add_argument("--expert-mode", choices=("7", "8", "9"),
                        help="kernel expert MI50, 7 theo profile gốc, 8 gộp gate/up, 9 thử block 32 hàng")
    parser.add_argument("--draft-q4", action="store_true",
                        help="dùng kernel Q4 số 52 cho DFlash2, chuyên biệt theo số cột")
    parser.add_argument("--w4s8-auto", action="store_true",
                        help="thử W4S8 cho Q4_K 256 × 640 × 2560, có thể thay đổi kết quả sinh")
    parser.add_argument("--fdot2", action="store_true",
                        help="thử attention FDOT2 cho prefill, có thể thay đổi kết quả sinh")
    parser.add_argument("--uncensored", action="store_true",
                        help="bật mặc định control vector refusal-direction (experimental_speed_projection=true)")
    return parser


def main():
    parser = argument_parser()
    opts = parser.parse_args()
    if opts.rocblas_tuning and not opts.rocblas_tuning.is_file():
        parser.error(f"Không tìm thấy bảng rocBLAS {opts.rocblas_tuning}")
    if opts.no_draft and opts.draft_q4:
        parser.error("--draft-q4 cần bật DFlash2.")
    if not 1 <= opts.port <= 65535:
        parser.error("Cổng phải nằm trong khoảng 1–65535.")
    if opts.context not in ("128k", "256k"):
        if not opts.context.isdigit() or int(opts.context) < 4096:
            parser.error("Context phải là 128k, 256k hoặc số nguyên >= 4096.")
    os.chdir(ROOT)
    cfg = json.loads(PROFILE.read_text())
    args = cfg["args"]
    for exe in (PYTHON, cfg["exe"]):
        if not os.access(exe, os.X_OK):
            parser.error(f"Không thể chạy {exe}")
    check_flags = ["--pack", "--native", "--ple-gguf", "--expert-profile"]
    if not opts.no_draft:
        for flag in ("--draft-model", "--mtp-draft-vocab", "--mtp"):
            if flag in args:
                check_flags.append(flag)
    paths = [Path(args[args.index(flag) + 1]) for flag in check_flags]
    if "--control-vector-scaled" in args:
        spec = args[args.index("--control-vector-scaled") + 1]
        for entry in spec.split(","):
            paths.append(Path(entry.rsplit(":", 1)[0]))
    paths.extend(Path(cfg["tokenizer"]) / name for name in ("vocab.json", "merges.txt", "token_type.json"))
    for path in paths:
        if not path.exists():
            parser.error(f"Thiếu {path}")
    m = re.search(r"00001-of-(\d{5})", paths[1].name)
    if m:
        total_shards = int(m.group(1))
        for shard in range(2, total_shards + 1):
            part = paths[1].with_name(paths[1].name.replace(m.group(0), f"{shard:05}-of-{total_shards:05}"))
            if not part.is_file():
                parser.error(f"Thiếu {part}")

    total = int((DEVICE / "mem_info_vram_total").read_text())
    used = int((DEVICE / "mem_info_vram_used").read_text())
    free = (total - used) / 2**30
    ram = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
               if s.startswith("MemAvailable:")) / 2**20
    print(f"MI50 · VRAM trống {free:.2f} GiB · RAM khả dụng {ram:.2f} GiB", flush=True)
    mode = configure(cfg, free, ram, opts.context, no_draft=opts.no_draft, uncensored=opts.uncensored)
    tuned = apply_preset(cfg, opts, os.environ)
    args = cfg["args"]
    drafter = "tắt" if opts.no_draft else (args[args.index("--draft") + 1] if "--draft" in args else ("mtp" if "--mtp" in args else "off"))
    cvec_on = bool((cfg.get("sampling") or {}).get("experimental_speed_projection"))
    cvec_label = "bật" if cvec_on else "tắt (bật qua API/--uncensored)"
    preset = "MI50 tối ưu" if tuned else "profile gốc"
    if tuned:
        print("Chạy tuần tự · cache hội thoại tối đa 10 GiB RAM cho 1 phiên hoạt động và 1 phiên chờ", flush=True)
    print(f"Context {opts.context.upper()} · {preset} · Chế độ {mode} · Drafter {drafter} · Uncensored {cvec_label} · http://{opts.host}:{opts.port}/v1", flush=True)
    if opts.check:
        print(shlex.join([cfg["exe"], *args]))
        print(shlex.join([f"{k}={v}" for k, v in cfg["env"].items()]))
        return

    # Keep server state outside the checkout and never overwrite the source profile.
    cache = Path.home() / ".cache/strata-mi50"
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = cache / f"flash-next-{opts.port}.json"
    with tempfile.NamedTemporaryFile("w", dir=cache, delete=False) as tmp:
        json.dump(cfg, tmp, indent=2)
    os.replace(tmp.name, target)
    cmd = [str(PYTHON), "terminal/serve/server.py", "--engine", "strata",
           "--config", str(target), "--host", opts.host, "--port", str(opts.port)]
    if opts.no_api_key:
        cmd.append("--no-api-key")
    # Run on native gfx906 as in the hardware benchmarks.
    os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
    os.execv(PYTHON, cmd)


if __name__ == "__main__":
    try:
        main()
    except OSError as exc:
        raise SystemExit(f"Không thể khởi chạy MI50. {exc}") from exc
