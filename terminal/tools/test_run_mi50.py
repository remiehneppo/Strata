"""Exercise the local MI50 profile without a model, GPU, or host environment changes."""
import json
from pathlib import Path
import runpy
import unittest


launcher = runpy.run_path(str(Path(__file__).resolve().parents[2] / "run-mi50.py"))
overrides = {
    "STRATA_MI50_HC_BF16": "1", "STRATA_PREFILL_RING": "320", "STRATA_I8_DEFER": "1",
    "STRATA_DF2_GEMM4": "52", "STRATA_ROCBLAS_TUNING": "inherited.txt",
}


class Mi50Preset(unittest.TestCase):
    def plan(self, *flags, vram=31, inherited=None):
        opts = launcher["argument_parser"]().parse_args(flags)
        cfg = json.loads(launcher["PROFILE"].read_text(encoding="utf-8"))
        launcher["configure"](cfg, vram, 60, opts.context, no_draft=opts.no_draft)
        env = dict(inherited or {})
        launcher["apply_preset"](cfg, opts, env)
        env.update(cfg["env"])
        return cfg["args"], env

    def test_baseline_clears_inherited_settings(self):
        args, env = self.plan("--baseline", inherited=dict(overrides, KEEP="ok"))
        self.assertEqual(env["KEEP"], "ok")
        self.assertFalse(overrides.keys() & env.keys())
        self.assertEqual(env["STRATA_EXP_MODE"], "7")
        self.assertNotIn("--prompt-cache-tail", args)
        self.assertEqual(args[args.index("--max-context") + 1], "262144")

    def test_draft_override_does_not_restore_prefetch(self):
        _, env = self.plan("--baseline", "--draft-q4", inherited=overrides)
        self.assertEqual(env["STRATA_DF2_GEMM4"], "52")
        self.assertNotIn("STRATA_PREFILL_RING", env)
        self.assertNotIn("STRATA_I8_DEFER", env)

    def test_baseline_explicit_overrides(self):
        args, env = self.plan("--baseline", "--hc-bf16", "--expert-prefetch", "--draft-q4",
                              "--rocblas-tuning", "explicit.txt", "--expert-mode", "9",
                              "--prompt-cache-tail", inherited=overrides)
        for key, value in dict(overrides, STRATA_ROCBLAS_TUNING=str(Path("explicit.txt").resolve())).items():
            self.assertEqual(env[key], value)
        self.assertEqual(env["STRATA_EXP_MODE"], "9")
        self.assertEqual(args.count("--prompt-cache-tail"), 1)

    def test_qsa_scorer_follows_context_and_override(self):
        key = "STRATA_SCORES_THREAD"
        self.assertEqual(self.plan()[1][key], "1")
        self.assertEqual(self.plan(inherited={key: "0"})[1][key], "0")
        self.assertNotIn(key, self.plan("--baseline", inherited={key: "1"})[1])
        self.assertNotIn(key, self.plan("--context", "128k")[1])
        self.assertNotIn(key, self.plan(vram=27)[1])

    def test_full_preset(self):
        args, env = self.plan()
        self.assertEqual(args[args.index("--max-context") + 1], "262144")
        self.assertIn("--prompt-cache-tail", args)
        for name in ("STRATA_GFX906_TOPK_WIDE", "STRATA_GFX906_Q8_PACKED_WAVE", "STRATA_HIP_SWIGLU_FUSED"):
            self.assertEqual(env[name], "1")
        self.assertEqual(env["STRATA_EXP_MODE"], "8")
        self.assertEqual(env["STRATA_DF2_GEMM4"], "52")

    def test_gguf_trim_only_for_resident_256k_preset(self):
        key = "STRATA_MI50_TRIM_GGUF"
        self.assertEqual(self.plan()[1][key], "1")
        self.assertEqual(self.plan(inherited={key: "0"})[1][key], "0")
        self.assertNotIn(key, self.plan("--baseline", inherited={key: "1"})[1])
        self.assertNotIn(key, self.plan("--context", "128k")[1])
        self.assertNotIn(key, self.plan(vram=27)[1])

    def test_smaller_context_and_limited_memory(self):
        for args, env in (self.plan("--context", "128k"), self.plan(vram=28)):
            self.assertNotIn("--prompt-cache-tail", args)
            self.assertFalse(overrides.keys() & env.keys())

    def test_two_conversations_share_one_worker(self):
        args, _ = self.plan()
        for flag, value in (("--conversation-cache-mib", "10240"), ("--conversation-cache-slots", "2")):
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn("--batch", args)
        self.assertNotIn("--parallel", args)
        for other, _ in (self.plan("--baseline"), self.plan("--context", "128k"), self.plan(vram=27)):
            self.assertEqual(other[other.index("--conversation-cache-mib") + 1], "8192")
            self.assertNotIn("--conversation-cache-slots", other)

    def test_host_snapshot_copy(self):
        copy = "STRATA_PARK_HOST_MEMCPY"
        threads = "STRATA_PARK_COPY_THREADS"
        args, env = self.plan()
        self.assertEqual((env[copy], env[threads]), ("1", "8"))
        self.assertNotIn("--conversation-cache-rewind-keep", args)
        _, env = self.plan(inherited={copy: "0", threads: "4"})
        self.assertEqual((env[copy], env[threads]), ("0", "4"))
        for _, env in (self.plan("--baseline", inherited={copy: "1", threads: "8"}),
                       self.plan("--context", "128k"), self.plan(vram=27)):
            self.assertNotIn(copy, env)
            self.assertNotIn(threads, env)

    def test_no_draft(self):
        args, env = self.plan("--no-draft", inherited=overrides)
        self.assertNotIn("--draft", args)
        self.assertNotIn("STRATA_DF2_GEMM4", env)
        self.assertEqual(args[args.index("--spec") + 1], "2")
