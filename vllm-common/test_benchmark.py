"""Autoconfig scaling: 1 vCPU through the largest fleet size (896)."""

from __future__ import annotations

import dataclasses
import itertools
import contextlib
import http.client
import http.server
import json
import os
import socket
import socketserver
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import benchmark as b

E2B, QWEN35, GEMMA26FP8, GEMMA26, GEMMA31, AWQ70 = b.DEFAULT_MODELS
SMOL = b.PROBE_MODEL
# Scenario fixtures: dense models of earlier default lineups, kept for the shapes the current lineup lacks
# (odd head counts, 40 heads, 8 KV heads, a 70B model of 39 GiB).
QWEN = b.ModelSpec("qwen-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", 0.5, num_attention_heads=14)
GEMMA = b.ModelSpec("gemma-2b", "google/gemma-2-2b-it", 2.0, num_attention_heads=8)
LLAMA8 = b.ModelSpec("llama-8b", "meta-llama/Llama-3.1-8B-Instruct", 8.0, num_attention_heads=32)
PHI4 = b.ModelSpec("phi-4", "microsoft/phi-4", 14.0, num_attention_heads=40)
LLAMA70 = b.ModelSpec("llama-70b", "test/llama-70b-4bit", 70.0, memory_gb=48.0)

ENV_KEYS = (
    "BENCHMARK_VLLM_VCPUS",
    "BENCHMARK_VLLM_NUMA_NODES",
    "BENCHMARK_VLLM_CPU_TOPOLOGY",
    "BENCHMARK_VLLM_CPU_PHYSICAL_TOPOLOGY",
    "BENCHMARK_VLLM_CPU_TP",
    "BENCHMARK_VLLM_CPU_DP",
    "BENCHMARK_VLLM_GPU_TP",
    "BENCHMARK_VLLM_GPU_DP",
    "BENCHMARK_VLLM_MAX_NUM_SEQS",
    "VLLM_CPU_OMP_THREADS_BIND",
    "VLLM_CPU_GPU_MEMORY_UTILIZATION",
)


class FakeMemory:
    def __init__(self, total_gb: float, avail_gb: float) -> None:
        self.total = int(total_gb * 1e9)
        self.available = int(avail_gb * 1e9)


def topology(n_numa: int, cpus_per_node: int) -> str:
    parts = []
    cpu = 0
    for _ in range(n_numa):
        parts.append(f"{cpu}-{cpu + cpus_per_node - 1}")
        cpu += cpus_per_node
    return "|".join(parts)


def bind_cpu_ids(bind: str) -> list[int]:
    ids: list[int] = []
    for part in bind.split("|"):
        ids.extend(b.parse_cpu_id_list(part))
    return ids


def chat_budget() -> b.BudgetPlan:
    return b.BudgetPlan(
        per_run_sec=240,
        total_runs=8,
        overall_timeout_sec=7200,
        reserve_sec=600,
    )


class CpuScalingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {key: os.environ.get(key) for key in ENV_KEYS}
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        b.reset_autoconfig_state()

    def tearDown(self) -> None:
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        b.reset_autoconfig_state()

    def _host(self, vcpus: int, n_numa: int, ram_gb: float = 2000.0) -> None:
        assert vcpus % n_numa == 0, "test topology must divide evenly"
        os.environ["BENCHMARK_VLLM_VCPUS"] = str(vcpus)
        os.environ["BENCHMARK_VLLM_NUMA_NODES"] = str(n_numa)
        os.environ["BENCHMARK_VLLM_CPU_TOPOLOGY"] = topology(n_numa, vcpus // n_numa)
        b.reset_autoconfig_state()
        b._HOST = b.HostProfile(vcpus=vcpus, ram_total_gb=ram_gb, ram_avail_gb=ram_gb * 0.9)

    def test_compact_parse_roundtrip(self) -> None:
        ids = [0, 1, 2, 5, 7, 8, 9]
        self.assertEqual(b.parse_cpu_id_list(b.compact_cpu_ids(ids)), ids)

    def test_one_vcpu_runs_a_single_rank(self) -> None:
        self._host(1, 1, ram_gb=8.0)
        self.assertEqual(b.cpu_tensor_parallel_size(SMOL), 1)
        self.assertEqual(b.cpu_data_parallel_size(SMOL), 1)
        bind = b.cpu_omp_threads_bind(SMOL)
        self.assertEqual(bind, "0")
        tuning = b.compute_tuning("cpu", SMOL, chat_budget(), max_model_len=2048)
        self.assertGreaterEqual(tuning.max_concurrency, 1)
        self.assertEqual(tuning.max_workers, 1)
        self.assertGreaterEqual(tuning.max_seconds_per_strategy, 1)
        self.assertLess(tuning.rampup_duration, tuning.max_seconds_per_strategy)
        self.assertGreaterEqual(
            tuning.max_seconds_per_strategy - tuning.rampup_duration, 1
        )

    def test_explicit_bind_keeps_smt_and_all_logical_cpus(self) -> None:
        # 96 advertised vCPUs, 2-way SMT, 2 sockets: auto would keep ~48 cores
        # on NUMA 0 only. Explicit bind must list every logical CPU (minus 1
        # reserved for the frontend).
        self._host(96, 2)
        bind = b.cpu_omp_threads_bind(SMOL)
        self.assertNotEqual(bind.lower(), "auto")
        ids = bind_cpu_ids(bind)
        self.assertEqual(len(ids), 95)
        self.assertEqual(len(set(ids)), 95)
        self.assertEqual(min(ids), 0)
        self.assertEqual(set(range(96)) - set(ids), {95})

    def test_smt_host_sizes_and_binds_from_physical_cores(self) -> None:
        """c8i.96xlarge: 384 vCPUs are 192 cores; sibling ranks contend."""
        self._host(384, 6, ram_gb=744.0)
        os.environ["BENCHMARK_VLLM_CPU_PHYSICAL_TOPOLOGY"] = topology(6, 32)
        b.reset_autoconfig_state()
        b._HOST = b.HostProfile(vcpus=384, ram_total_gb=744.0, ram_avail_gb=720.0)

        with mock.patch.object(b, "virtual_memory", lambda: FakeMemory(744.0, 720.0)):
            self.assertEqual(b.cpu_data_parallel_size(SMOL), 12)
            ids = bind_cpu_ids(b.cpu_omp_threads_bind(SMOL))
        self.assertEqual(len(ids), 191)
        self.assertEqual(len(set(ids)), 191)
        self.assertLess(max(ids), 192)

    def test_smol_adds_dp_replicas_on_large_boxes(self) -> None:
        self._host(896, 8)
        with mock.patch.object(b, "virtual_memory", lambda: FakeMemory(2000.0, 1800.0)):
            self.assertEqual(b.cpu_tensor_parallel_size(SMOL), 1)
            dp = b.cpu_data_parallel_size(SMOL)
            bind = b.cpu_omp_threads_bind(SMOL)
        self.assertGreaterEqual(dp, 8)
        self.assertLessEqual(dp, b.MAX_CPU_DP)
        parts = bind.split("|")
        self.assertEqual(len(parts), dp)
        self.assertEqual(len(bind_cpu_ids(bind)), 895)

    def test_llama8_uses_tp_across_numa(self) -> None:
        self._host(896, 8)
        self.assertEqual(b.cpu_tensor_parallel_size(LLAMA8), 8)
        dp = b.cpu_data_parallel_size(LLAMA8)
        self.assertGreaterEqual(dp, 1)
        bind = b.cpu_omp_threads_bind(LLAMA8)
        self.assertEqual(len(bind.split("|")), 8 * dp)

    def test_rampup_does_not_eat_throughput_stage(self) -> None:
        """The old v/4 rampup hit 24s at 96 cores and 30s at 128+, with ~40s stages."""
        measure = {}
        for vcpus, numa in ((1, 1), (48, 2), (96, 2), (192, 4), (416, 8), (896, 8)):
            self._host(vcpus, numa)
            tuning = b.compute_tuning("cpu", SMOL, chat_budget(), max_model_len=2048)
            leftover = tuning.max_seconds_per_strategy - tuning.rampup_duration
            measure[vcpus] = leftover
            self.assertLessEqual(tuning.rampup_duration, b.RAMPUP_MAX_SEC)
            self.assertGreaterEqual(leftover, b.MIN_THROUGHPUT_MEASURE_SEC - 1)
        self.assertGreaterEqual(measure[896], measure[96] - 5)

    def test_user_bind_override_is_kept(self) -> None:
        self._host(16, 1)
        os.environ["VLLM_CPU_OMP_THREADS_BIND"] = "0-7"
        self.assertEqual(b.cpu_omp_threads_bind(SMOL), "0-7")

    def test_auto_env_still_gets_explicit_lists(self) -> None:
        self._host(8, 1)
        os.environ["VLLM_CPU_OMP_THREADS_BIND"] = "auto"
        bind = b.cpu_omp_threads_bind(SMOL)
        self.assertNotEqual(bind.lower(), "auto")
        self.assertTrue(bind.replace("-", "").replace(",", "").replace("|", "").isdigit())

    def test_max_num_seqs_env_override(self) -> None:
        self._host(32, 1)
        os.environ["BENCHMARK_VLLM_MAX_NUM_SEQS"] = "7"
        b.reset_autoconfig_state()
        tuning = b.compute_tuning("cpu", SMOL, chat_budget(), max_model_len=2048)
        self.assertEqual(tuning.max_num_seqs, 7)

    def test_ranks_per_memory_node_counts_colocated_ranks(self) -> None:
        self._host(32, 1)
        self.assertEqual(b.cpu_ranks_per_memory_node(SMOL, 1, 1), 1)
        self.assertEqual(b.cpu_ranks_per_memory_node(SMOL, 1, 4), 4)
        self._host(96, 4)
        self.assertEqual(b.cpu_ranks_per_memory_node(SMOL, 1, 4), 1)
        self.assertEqual(b.cpu_ranks_per_memory_node(SMOL, 1, 12), 3)
        os.environ["VLLM_CPU_OMP_THREADS_BIND"] = "nobind"
        self.assertEqual(b.cpu_ranks_per_memory_node(SMOL, 1, 4), 4)

    def test_dp_ranks_split_the_numa_memory_budget(self) -> None:
        """Each CPU worker reserves util × its NUMA node's RAM, so DP must divide it.

        Regression: r8i.8xlarge (32 vCPU, 1 node, 266 GB) served util=0.50 to every
        rank, so DP=2 asked for 266 GB of a 263 GB node and EngineCore_DP0 died.
        """
        self._host(512, 1, ram_gb=266.0)
        with mock.patch.object(b, "virtual_memory", lambda: FakeMemory(266.0, 262.8)):
            for dp in (1, 2, 4, 8, 16, b.MAX_CPU_DP):
                os.environ["BENCHMARK_VLLM_CPU_DP"] = str(dp)
                b.reset_autoconfig_state()
                b._HOST = b.HostProfile(vcpus=512, ram_total_gb=266.0, ram_avail_gb=262.8)
                ranks = b.cpu_ranks_per_memory_node(SMOL)
                self.assertEqual(ranks, dp)
                tuning = b.compute_tuning("cpu", SMOL, chat_budget(), max_model_len=2048)
                reserved_gb = tuning.kv_memory_util * ranks * 266.0
                self.assertLessEqual(
                    reserved_gb,
                    262.8 * b.CPU_NODE_MEMORY_BUDGET,
                    f"dp={dp} over-reserves RAM",
                )
                self.assertTrue(
                    b.workload_kv_fits(SMOL, "cpu", 2048, tuning.kv_memory_util),
                    f"dp={dp} left no usable KV cache",
                )

    def test_single_rank_keeps_the_full_memory_fraction(self) -> None:
        self._host(96, 4, ram_gb=1536.0)
        with mock.patch.object(b, "virtual_memory", lambda: FakeMemory(1536.0, 1500.0)):
            os.environ["BENCHMARK_VLLM_CPU_DP"] = "4"
            b.reset_autoconfig_state()
            b._HOST = b.HostProfile(vcpus=96, ram_total_gb=1536.0, ram_avail_gb=1500.0)
            self.assertEqual(b.cpu_ranks_per_memory_node(SMOL), 1)
            tuning = b.compute_tuning("cpu", SMOL, chat_budget(), max_model_len=2048)
            self.assertAlmostEqual(tuning.kv_memory_util, 0.50, places=2)

    def test_small_node_reserves_vllm_startup_memory(self) -> None:
        """A 4 GiB node needs headroom for processes created after preflight."""
        self._host(2, 1, ram_gb=4.0)
        with mock.patch.object(b, "virtual_memory", lambda: FakeMemory(4.0, 3.55)):
            b.reset_autoconfig_state()
            b._HOST = b.HostProfile(vcpus=2, ram_total_gb=4.0, ram_avail_gb=3.55)
            tuning = b.compute_tuning("cpu", SMOL, chat_budget(), max_model_len=2048)
            self.assertGreaterEqual(tuning.kv_memory_util, 0.39)
            self.assertLessEqual(tuning.kv_memory_util, 0.43)

    def test_kv_bytes_come_from_model_config(self) -> None:
        metadata = b.ModelMetadata(
            weight_bytes=16 * 1024**3,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
            torch_dtype="bfloat16",
            source="test",
        )
        with mock.patch.object(b, "model_metadata", lambda _spec: metadata):
            # K+V × 32 layers × 8 KV heads × 128 head_dim × bf16.
            self.assertEqual(b.kv_bytes_per_token(LLAMA8, tp=1), 131_072)
            self.assertEqual(b.kv_bytes_per_token(LLAMA8, tp=4), 32_768)

    def test_worker_memory_scales_weights_for_float32_upcast(self) -> None:
        """No-bf16 CPU hosts serve float32; a bf16 checkpoint upcast on load
        doubles the resident weight footprint, so the preflight estimate must
        double too or it will under-predict OOMs (as seen live on Neoverse-N1)."""
        metadata = b.ModelMetadata(
            weight_bytes=16 * 1024**3,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
            torch_dtype="bfloat16",
            source="test",
        )
        with mock.patch.object(b, "model_metadata", lambda _spec: metadata):
            bf16_worker = b.model_worker_memory_gb(
                LLAMA8, tp=1, max_model_len=2048, dtype="bfloat16"
            )
            fp32_worker = b.model_worker_memory_gb(
                LLAMA8, tp=1, max_model_len=2048, dtype="float32"
            )
            # Weights double (16 GiB * 1.10 -> 17.6 GiB extra); KV also doubles
            # since kv_bytes_per_token follows the same explicit dtype.
            self.assertGreater(fp32_worker, 2 * bf16_worker - 1.0)

    def test_worker_memory_matches_native_dtype_when_no_upcast(self) -> None:
        """A host that can actually serve bfloat16 shouldn't pay the upcast
        penalty: dtype == checkpoint's native dtype keeps the old estimate."""
        metadata = b.ModelMetadata(
            weight_bytes=16 * 1024**3,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
            torch_dtype="bfloat16",
            source="test",
        )
        with mock.patch.object(b, "model_metadata", lambda _spec: metadata):
            no_dtype = b.model_worker_memory_gb(LLAMA8, tp=1, max_model_len=2048)
            bf16_worker = b.model_worker_memory_gb(
                LLAMA8, tp=1, max_model_len=2048, dtype="bfloat16"
            )
            self.assertAlmostEqual(no_dtype, bf16_worker)

    def test_nobind_large_model_is_rejected_per_memory_node(self) -> None:
        """Aggregate RAM is not enough: all nobind workers allocate on node 0."""
        self._host(384, 6, ram_gb=3000.0)
        metadata = b.ModelMetadata(
            weight_bytes=16 * 1024**3,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
            torch_dtype="bfloat16",
            source="test",
        )
        with (
            mock.patch.object(b, "model_metadata", lambda _spec: metadata),
            mock.patch.object(b, "current_ram_gb", lambda: (3000.0, 2940.0)),
        ):
            explicit = b.cpu_layout_memory_plan(
                LLAMA8, tp=1, dp=24, max_model_len=2048
            )
            self.assertTrue(explicit["fits"])
            self.assertEqual(max(n["ranks"] for n in explicit["nodes"]), 4)
            os.environ["VLLM_CPU_OMP_THREADS_BIND"] = "nobind"
            nobind = b.cpu_layout_memory_plan(
                LLAMA8, tp=1, dp=24, max_model_len=2048
            )
            self.assertFalse(nobind["fits"])
            self.assertEqual(nobind["nodes"][0]["ranks"], 24)
            self.assertGreater(
                nobind["nodes"][0]["required_gib"],
                nobind["nodes"][0]["budget_gib"],
            )

    def test_gpu_fit_is_per_device_not_aggregate_vram(self) -> None:
        metadata = b.ModelMetadata(
            weight_bytes=40 * 1024**3,
            num_hidden_layers=40,
            num_attention_heads=40,
            num_key_value_heads=8,
            hidden_size=5120,
            torch_dtype="bfloat16",
            source="test",
        )
        gpu = {
            "gpu_count": 4,
            "gpu_model": "test",
            "vram_gb": 24.0,
            "total_vram_gb": 96.0,
            "vram_per_device_gb": [24.0] * 4,
        }
        with (
            mock.patch.object(b, "model_metadata", lambda _spec: metadata),
            mock.patch.object(b, "gpu_info", lambda: gpu),
        ):
            self.assertFalse(
                b.gpu_layout_memory_plan(
                    PHI4, tp=1, dp=4, max_model_len=2048
                )["fits"]
            )
            self.assertTrue(
                b.gpu_layout_memory_plan(
                    PHI4, tp=4, dp=1, max_model_len=2048
                )["fits"]
            )

    def test_default_model_ladder_contains_larger_models(self) -> None:
        names = [spec.short_name for spec in b.DEFAULT_MODELS]
        self.assertEqual(
            names,
            ["gemma-4-e2b", "qwen3.5-9b", "gemma-4-26b-a4b-fp8", "gemma-4-26b-a4b", "gemma-4-31b", "llama-70b-awq"],
        )
        self.assertTrue(all(spec.revision for spec in b.DEFAULT_MODELS))
        self.assertTrue(all(len(spec.revision) == 40 for spec in b.DEFAULT_MODELS))

    def test_max_num_seqs_is_capped_by_config_derived_kv_budget(self) -> None:
        self._host(32, 1, ram_gb=64.0)
        metadata = b.ModelMetadata(
            weight_bytes=16 * 1024**3,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=4096,
            torch_dtype="bfloat16",
            source="test",
        )
        with (
            mock.patch.object(b, "model_metadata", lambda _spec: metadata),
            mock.patch.object(b, "current_ram_gb", lambda: (64.0, 60.0)),
        ):
            cap = b.max_sequences_for_layout(
                LLAMA8,
                mode="cpu",
                tp=1,
                dp=1,
                max_model_len=2048,
                cpu_memory_util=0.5,
                gpu_memory_util_value=0.9,
            )
            # 16 GiB weights + runtime leave a finite KV budget; the cap is
            # computed from the exact 128 KiB/token config footprint.
            self.assertGreater(cap, 1)
            self.assertLess(cap, 128)

    def test_c8i_style_colocated_ranks_leave_kv_headroom(self) -> None:
        """c8i.96xlarge: 384 vCPU / 6 NUMA — DP packs 4 ranks/node; util must not OOM.

        Regression: budget 0.85 sized util so 4×(util×MemTotal) matched free RAM
        exactly; sequential KV alloc on the last rank failed with
        "Available memory on node … less than requested memory for kv".
        """
        self._host(384, 6, ram_gb=744.0)
        with mock.patch.object(b, "virtual_memory", lambda: FakeMemory(744.0, 720.0)):
            b.reset_autoconfig_state()
            b._HOST = b.HostProfile(vcpus=384, ram_total_gb=744.0, ram_avail_gb=720.0)
            dp = b.cpu_data_parallel_size(SMOL)
            ranks = b.cpu_ranks_per_memory_node(SMOL)
            self.assertEqual(dp, 24)
            self.assertEqual(ranks, 4)
            tuning = b.compute_tuning("cpu", SMOL, chat_budget(), max_model_len=4096)
            node_total = 744.0 / 6.0
            node_avail = 720.0 / 6.0
            reserved = tuning.kv_memory_util * ranks * node_total
            # After (ranks-1) full reservations, one more util×total chunk must fit.
            leftover = node_avail - reserved * (ranks - 1) / ranks
            self.assertGreaterEqual(
                leftover,
                tuning.kv_memory_util * node_total,
                "last colocated rank would KV-OOM",
            )
            self.assertLessEqual(
                reserved,
                node_avail * b.CPU_NODE_MEMORY_BUDGET,
            )

    def test_guidellm_profile_spec_is_v07_shape(self) -> None:
        self._host(32, 1)
        tuning = b.compute_tuning("cpu", SMOL, chat_budget(), max_model_len=2048)
        sweep = b.guidellm_profile_spec("sweep", str(tuning.sweep_size), tuning)
        self.assertIn("kind=sweep", sweep)
        self.assertIn(f"sweep_size={tuning.sweep_size}", sweep)
        self.assertIn(f"max_concurrency={tuning.max_concurrency}", sweep)
        self.assertIn(f"warmup={tuning.warmup}", sweep)
        throughput = b.guidellm_profile_spec("throughput", "8", tuning)
        self.assertIn("kind=throughput", throughput)
        self.assertIn("max_concurrency=8", throughput)

    def test_quantized_70b_preflight_matches_pipeline_parallel_server(self) -> None:
        metadata = b.ModelMetadata(
            weight_bytes=48 * 1024**3,
            num_hidden_layers=80,
            num_attention_heads=64,
            num_key_value_heads=8,
            hidden_size=8192,
            torch_dtype="bfloat16",
            source="test",
            head_dim=128,
        )
        gpu = {
            "gpu_count": 4,
            "gpu_model": "test",
            "vram_gb": 24.0,
            "total_vram_gb": 96.0,
            "vram_per_device_gb": [24.0] * 4,
            "available_vram_per_device_gb": [24.0] * 4,
        }
        with (
            mock.patch.object(b, "model_metadata", lambda _spec: metadata),
            mock.patch.object(b, "gpu_info", lambda: gpu),
        ):
            plan = b.model_host_plan(LLAMA70, "gpu")
            self.assertTrue(plan["runnable"])
            # 48 GiB of weights need 3 of the 24 GB GPUs: 3 stages, or 4 GPUs of tensor and pipeline parallelism.
            self.assertEqual(
                plan["feasible_layouts"],
                [
                    {"tp": 1, "dp": 1, "pp": 3},
                    {"tp": 4, "dp": 1, "pp": 1},
                    {"tp": 2, "dp": 1, "pp": 2},
                    {"tp": 1, "dp": 1, "pp": 4},
                ],
            )


class CpuDtypeAndGpuCompatTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dtype = os.environ.get("VLLM_CPU_DTYPE")
        os.environ.pop("VLLM_CPU_DTYPE", None)
        b.reset_autoconfig_state()

    def tearDown(self) -> None:
        os.environ.pop("VLLM_CPU_DTYPE", None)
        if self._dtype is None:
            os.environ.pop("VLLM_CPU_DTYPE", None)
        else:
            os.environ["VLLM_CPU_DTYPE"] = self._dtype
        b.reset_autoconfig_state()

    def test_cpu_flags_parse_arm_features(self) -> None:
        cpuinfo = (
            "processor\t: 0\n"
            "Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp\n"
            "CPU part\t: 0xd0c\n"
        )
        with mock.patch("builtins.open", mock.mock_open(read_data=cpuinfo)):
            b.get_cpu_flags.cache_clear()
            flags = b.get_cpu_flags()
        self.assertIn("asimd", flags)
        self.assertNotIn("bf16", flags)
        self.assertFalse(b.cpu_has_bf16())

    def test_cpu_flags_detect_arm_bf16(self) -> None:
        cpuinfo = "Features\t: fp asimd bf16 sve\n"
        with mock.patch("builtins.open", mock.mock_open(read_data=cpuinfo)):
            b.get_cpu_flags.cache_clear()
            self.assertTrue(b.cpu_has_bf16())

    def test_cpu_serve_dtype_float32_without_bf16(self) -> None:
        with mock.patch.object(b, "cpu_has_bf16", return_value=False):
            self.assertEqual(b.cpu_serve_dtype(SMOL), "float32")

    def test_cpu_serve_dtype_bfloat16_with_bf16(self) -> None:
        with mock.patch.object(b, "cpu_has_bf16", return_value=True):
            self.assertEqual(b.cpu_serve_dtype(SMOL), "bfloat16")

    def test_cpu_serve_dtype_override(self) -> None:
        os.environ["VLLM_CPU_DTYPE"] = "float32"
        with mock.patch.object(b, "cpu_has_bf16", return_value=True):
            self.assertEqual(b.cpu_serve_dtype(SMOL), "float32")

    def test_gpu_supports_ampere(self) -> None:
        info = {"compute_capabilities": [(8, 9), (8, 9)]}
        self.assertTrue(b.gpu_supports_current_image(info))

    def test_gpu_rejects_turing(self) -> None:
        info = {"compute_capabilities": [(7, 5), (7, 5)]}
        self.assertFalse(b.gpu_supports_current_image(info))

    def test_gpu_unknown_caps_allowed(self) -> None:
        self.assertTrue(b.gpu_supports_current_image({"compute_capabilities": []}))


class DiskLadderTests(unittest.TestCase):
    def test_model_fits_disk_uses_free_space_and_headroom(self) -> None:
        weights_gib = 10.0
        with (
            mock.patch.object(b, "model_download_gb", return_value=weights_gib),
            mock.patch.object(b, "disk_usage") as usage,
        ):
            usage.return_value.free = int(40e9)
            self.assertTrue(b.model_fits_disk(SMOL))
            usage.return_value.free = int(30e9)  # 10.7 GB weights + 20 GB headroom do not fit
            self.assertFalse(b.model_fits_disk(SMOL))

    def test_remove_model_cache_deletes_only_that_model(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            mine = Path(tmp) / ("models--" + SMOL.model_id.replace("/", "--"))
            other = Path(tmp) / "models--other--model"
            for folder in (mine, other):
                (folder / "blobs").mkdir(parents=True)
            with mock.patch.object(b, "MODELS_DIR", tmp):
                b.remove_model_cache(SMOL)
            self.assertFalse(mine.exists())
            self.assertTrue(other.exists())

    def test_download_weights_fetches_only_the_weight_files(self) -> None:
        files = [("model-00001-of-00002.safetensors", 1), ("model-00002-of-00002.safetensors", 1)]
        with (
            mock.patch.object(b, "_weight_files_from_repo", return_value=(files, {})),
            mock.patch.object(b, "run") as run,
            mock.patch.object(b, "MODELS_DIR", "/models"),
        ):
            run.return_value.returncode = 0
            b.download_weights(GEMMA, b.monotonic())
        self.assertEqual(
            run.call_args.args[0],
            [
                "hf",
                "download",
                GEMMA.model_id,
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "--cache-dir",
                "/models",
            ],
        )
        self.assertEqual(run.call_args.kwargs["timeout"], b.WEIGHT_DOWNLOAD_TIMEOUT_SEC)

    def test_download_weights_pins_the_revision(self) -> None:
        with (
            mock.patch.object(b, "_weight_files_from_repo", return_value=([("m.safetensors", 1)], {})),
            mock.patch.object(b, "run") as run,
        ):
            run.return_value.returncode = 0
            b.download_weights(GEMMA26, b.monotonic())
        self.assertEqual(run.call_args.args[0][-2:], ["--revision", GEMMA26.revision])

    def test_download_weights_timeout_stays_inside_the_overall_budget(self) -> None:
        files = [("m.safetensors", 1)]
        started = b.monotonic() - b.OVERALL_TIMEOUT_SEC + 60  # one minute left
        with (
            mock.patch.object(b, "_weight_files_from_repo", return_value=(files, {})),
            mock.patch.object(b, "run") as run,
        ):
            run.return_value.returncode = 0
            b.download_weights(GEMMA, started)
        self.assertLessEqual(run.call_args.kwargs["timeout"], 60)

    def test_download_weights_failure_leaves_the_download_to_vllm(self) -> None:
        files = [("m.safetensors", 1)]
        with (
            mock.patch.object(b, "_weight_files_from_repo", side_effect=RuntimeError("hub down")),
            mock.patch.object(b, "run") as run,
            self.assertLogs(b.logger, "WARNING"),
        ):
            b.download_weights(GEMMA, b.monotonic())
        run.assert_not_called()
        with (
            mock.patch.object(b, "_weight_files_from_repo", return_value=(files, {})),
            mock.patch.object(b, "run", side_effect=b.TimeoutExpired("hf", 1)),
            self.assertLogs(b.logger, "WARNING"),
        ):
            b.download_weights(GEMMA, b.monotonic())
        with (
            mock.patch.object(b, "_weight_files_from_repo", return_value=(files, {})),
            mock.patch.object(b, "run") as run,
            self.assertLogs(b.logger, "WARNING") as logs,
        ):
            run.return_value.returncode = 1
            run.return_value.stderr = "401 Unauthorized"
            b.download_weights(GEMMA, b.monotonic())
        self.assertIn("401 Unauthorized", logs.output[0])

    def test_run_model_downloads_nothing_when_every_workload_is_skipped(self) -> None:
        with (
            mock.patch.object(b, "per_workload_server_enabled", return_value=True),
            mock.patch.object(b, "init_benchmark_tuning"),
            mock.patch.object(b, "workload_kv_fits", return_value=False),
            mock.patch.object(b, "download_weights") as download,
            mock.patch.object(b, "start_server") as start,
        ):
            b.run_model(GEMMA, "cpu", b.monotonic())
        download.assert_not_called()
        start.assert_not_called()


class TextOnlyWeightsTest(unittest.TestCase):
    def test_the_encoders_and_the_mtp_head_do_not_count(self) -> None:
        tensors = {
            "model.language_model.layers.0.mlp.up_proj.weight": 100,
            "model.language_model.embed_tokens.weight": 50,
            "lm_head.weight": 20,
            "model.vision_tower.encoder.layers.0.weight": 7,
            "model.audio_tower.layers.0.weight": 5,
            "model.embed_vision.embedding_projection.weight": 3,
            "model.embed_audio.embedding_projection.weight": 2,
            "model.visual.blocks.0.attn.weight": 11,  # Qwen3.5
            "mtp.layers.0.weight": 13,
        }
        self.assertEqual(b.text_only_tensor_bytes(tensors), 170)

    def test_download_size_counts_every_file_and_memory_the_text_model(self) -> None:
        meta = b.ModelMetadata(
            weight_bytes=9 * 1024**3,
            download_bytes=10 * 1024**3,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=1,
            hidden_size=64,
            torch_dtype="bfloat16",
            source="test",
        )
        with mock.patch.object(b, "model_metadata", lambda _spec: meta):
            self.assertEqual(b.model_memory_gb(E2B), 9.0)
            self.assertEqual(b.model_download_gb(E2B), 10.0)

    def test_linear_attention_layers_have_no_kv_cache(self) -> None:
        with mock.patch.object(b, "model_metadata", fake_metadata):
            full = dataclasses.replace(fake_metadata(QWEN35), num_kv_layers=None)
            self.assertEqual(b.kv_bytes_per_token(QWEN35), 2 * 8 * 4 * 256 * 2)
        with mock.patch.object(b, "model_metadata", lambda _spec: full):
            self.assertEqual(b.kv_bytes_per_token(QWEN35), 2 * 32 * 4 * 256 * 2)

    def test_metadata_reads_the_text_config_of_a_multimodal_checkpoint(self) -> None:
        import tempfile

        config = {
            "text_config": {
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "hidden_size": 4096,
                "dtype": "bfloat16",
                "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            },
            "vision_config": {},
        }
        files = [("a.safetensors", 3 * 1024**3)]
        b.model_metadata.cache_clear()
        self.addCleanup(b.model_metadata.cache_clear)
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, {"BENCHMARK_VLLM_TEST_HF_METADATA": "1"}),
            mock.patch.object(b, "MODELS_DIR", tmp),
            mock.patch.object(b, "_weight_files_from_repo", return_value=(files, config)),
            mock.patch.object(b, "_text_only_weight_bytes", return_value=2 * 1024**3),
        ):
            meta = b.model_metadata(QWEN35)
        self.assertEqual((meta.weight_bytes, meta.download_bytes), (2 * 1024**3, 3 * 1024**3))
        self.assertEqual((meta.torch_dtype, meta.num_kv_layers), ("bfloat16", 1))

    def test_a_stopped_cpu_server_is_waited_for_until_its_memory_is_back(self) -> None:
        gib = 1024**3
        with (
            mock.patch.object(b, "sleep") as sleep,
            mock.patch.object(
                b, "virtual_memory", side_effect=[mock.Mock(available=n * gib) for n in (70, 100, 120, 120.1)]
            ),
        ):
            b.wait_for_memory_release(timeout_sec=60)
        self.assertEqual(sleep.call_count, 3)

    def test_the_server_start_timeout_grows_with_the_weights(self) -> None:
        small, large = (
            dataclasses.replace(fake_metadata(spec), weight_bytes=gib * 1024**3)
            for spec, gib in ((SMOL, 0), (AWQ70, 40))
        )
        for mode, base in (("gpu", b.SERVER_START_TIMEOUT_GPU_SEC), ("cpu", b.SERVER_START_TIMEOUT_CPU_SEC)):
            with mock.patch.object(b, "model_metadata", lambda _spec: small):
                self.assertEqual(b.server_start_timeout_sec(mode, SMOL), base)
            with mock.patch.object(b, "model_metadata", lambda _spec: large):
                self.assertEqual(b.server_start_timeout_sec(mode, AWQ70), base + 40 * b.SERVER_START_SEC_PER_GIB)


class SplitRunTest(unittest.TestCase):
    """Behaviour of one model per process: setup result, fixed budget, files owned by the fetcher."""

    def test_setup_result_skips_by_model_id_and_fixes_the_budget(self) -> None:
        with (
            mock.patch.object(b, "requested_models", return_value=[SMOL, GEMMA]),
            mock.patch.object(b, "model_supported_on_mode", return_value=True),
            mock.patch.object(b, "model_fits", side_effect=lambda spec, mode: spec is SMOL),
            mock.patch.object(b, "model_host_plan", return_value={"reason": "too big"}),
            mock.patch.object(b, "autoconfig_enabled", return_value=True),
            mock.patch.object(b, "compute_budget", return_value=chat_budget()),
        ):
            result = b.setup_result("cpu")
        self.assertEqual(result["skip"], {GEMMA.model_id: "too big"})
        self.assertEqual(result["env"], {"BENCHMARK_VLLM_PER_RUN_BUDGET_SEC": "240"})

    def test_setup_result_skips_the_checkpoints_of_the_other_host_type(self) -> None:
        with (
            mock.patch.object(b.cli_args, "models", None),
            mock.patch.object(b, "model_fits", return_value=True),
            mock.patch.object(b, "autoconfig_enabled", return_value=False),
        ):
            cpu = b.setup_result("cpu")["skip"]
            gpu = b.setup_result("gpu")["skip"]
        self.assertIn(GEMMA26FP8.model_id, cpu)
        self.assertNotIn(GEMMA26.model_id, cpu)
        self.assertIn(GEMMA26.model_id, gpu)
        self.assertNotIn(GEMMA26FP8.model_id, gpu)

    def test_the_probe_model_is_a_tiny_model_outside_the_lineup(self) -> None:
        self.assertNotIn(SMOL, b.DEFAULT_MODELS)
        self.assertLess(SMOL.params_b, 1)
        with mock.patch.dict(os.environ, {"VLLM_PROBE_MODEL": ""}):
            self.assertEqual(b.probe_model_spec(), SMOL)

    def test_budget_env_overrides_the_computed_budget(self) -> None:
        with mock.patch.dict(os.environ, {"BENCHMARK_VLLM_PER_RUN_BUDGET_SEC": "77"}):
            self.assertEqual(b.compute_budget("cpu").per_run_sec, 77)

    def test_keep_models_skips_the_disk_check(self) -> None:
        with (
            mock.patch.dict(os.environ, {"BENCHMARK_VLLM_KEEP_MODELS": "1"}),
            mock.patch.object(b, "disk_usage", return_value=mock.Mock(free=1)),
        ):
            self.assertTrue(b.model_fits_disk(SMOL))
        with mock.patch.object(b, "disk_usage", return_value=mock.Mock(free=1)):
            self.assertFalse(b.model_fits_disk(SMOL))

    def test_keep_models_skips_download_and_removal(self) -> None:
        with (
            mock.patch.dict(os.environ, {"BENCHMARK_VLLM_KEEP_MODELS": "1"}),
            mock.patch.object(b, "_weight_files_from_repo") as listing,
            mock.patch.object(b.shutil, "rmtree") as rmtree,
        ):
            b.download_weights(SMOL, b.monotonic())
            b.remove_model_cache(SMOL)
        listing.assert_not_called()
        rmtree.assert_not_called()

    def test_keep_models_reads_the_config_outside_the_models_dir(self) -> None:
        with mock.patch.object(b, "_weight_files_in", return_value=([], {})) as listing:
            b._weight_files_from_repo(SMOL)
            with mock.patch.dict(os.environ, {"BENCHMARK_VLLM_KEEP_MODELS": "1"}):
                b._weight_files_from_repo(SMOL)
        standalone, owned = (call.args[1] for call in listing.call_args_list)
        self.assertEqual(standalone, b.MODELS_DIR)
        self.assertNotEqual(owned, b.MODELS_DIR)

    def test_setup_skips_models_unsupported_on_the_host_type(self) -> None:
        with (
            mock.patch.object(b.cli_args, "models", None),
            mock.patch.object(b, "model_fits", return_value=True),
            mock.patch.object(b, "autoconfig_enabled", return_value=False),
        ):
            result = b.setup_result("cpu")
        unsupported = {s.model_id for s in b.DEFAULT_MODELS if not b.model_supported_on_mode(s, "cpu")}
        self.assertTrue(unsupported)
        self.assertEqual(set(result["skip"]), unsupported)
        self.assertEqual(result["env"], {})


# Hugging Face config values of the default models: (weight GiB, layers, heads, KV heads, hidden).
MODEL_CONFIGS = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": (0.25, 30, 9, 3, 576),
    "Qwen/Qwen2.5-0.5B-Instruct": (0.92, 24, 14, 2, 896),
    "google/gemma-2-2b-it": (4.9, 26, 8, 4, 2304),
    "meta-llama/Llama-3.1-8B-Instruct": (15.0, 32, 32, 8, 4096),
    "microsoft/phi-4": (27.3, 40, 40, 10, 5120),
    "test/llama-70b-4bit": (39.0, 80, 64, 8, 8192),
    "casperhansen/llama-3.3-70b-instruct-awq": (37.0, 80, 64, 8, 8192),
    # text-only weights, without the vision and audio encoders
    "google/gemma-4-E2B-it": (8.66, 35, 8, 1, 1536),
    "Qwen/Qwen3.5-9B": (16.68, 32, 16, 4, 4096),
    "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic": (25.6, 30, 16, 8, 2816),
    "google/gemma-4-26B-A4B-it": (47.0, 30, 16, 8, 2816),
    "RedHatAI/gemma-4-31B-it-FP8-dynamic": (29.9, 60, 32, 16, 5376),
}


# (intermediate size, vocabulary size, tied embeddings, head dim, layers with a KV cache) of the same
# models; None where the model has no such setting (the head dim is then hidden size / heads).
MODEL_EXTRAS = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": (1536, 49152, True, None, None),
    "Qwen/Qwen2.5-0.5B-Instruct": (4864, 151936, True, None, None),
    "google/gemma-2-2b-it": (9216, 256000, True, None, None),
    "meta-llama/Llama-3.1-8B-Instruct": (14336, 128256, False, None, None),
    "microsoft/phi-4": (17920, 100352, False, None, None),
    "test/llama-70b-4bit": (28672, 128256, False, None, None),
    "casperhansen/llama-3.3-70b-instruct-awq": (28672, 128256, False, None, None),
    "google/gemma-4-E2B-it": (6144, 262144, True, 256, None),
    "Qwen/Qwen3.5-9B": (12288, 248320, False, 256, 8),
    "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic": (2112, 262144, True, 256, None),
    "google/gemma-4-26B-A4B-it": (2112, 262144, True, 256, None),
    "RedHatAI/gemma-4-31B-it-FP8-dynamic": (21504, 262144, True, 256, None),
}


def fake_metadata(spec: b.ModelSpec) -> b.ModelMetadata:
    weight_gib, layers, heads, kv_heads, hidden = MODEL_CONFIGS[spec.model_id]
    intermediate, vocab, tied, head_dim, kv_layers = MODEL_EXTRAS.get(
        spec.model_id, (None, None, None, None, None)
    )
    return b.ModelMetadata(
        head_dim=head_dim,
        num_kv_layers=kv_layers,
        intermediate_size=intermediate,
        vocab_size=vocab,
        tie_word_embeddings=tied,
        weight_bytes=int(weight_gib * 1024**3),
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        hidden_size=hidden,
        torch_dtype="bfloat16",
        source="test",
    )


def fake_gpus(count: int, vram_gb: float) -> dict[str, object]:
    return {
        "gpu_count": count,
        "gpu_model": "test",
        "vram_gb": vram_gb,
        "total_vram_gb": vram_gb * count,
        "vram_per_device_gb": [vram_gb] * count,
        "available_vram_per_device_gb": [vram_gb] * count,
    }


# Layouts (tp, pp, dp) that `gpu_layout` chose before it searched for KV headroom and pipeline
# parallelism, found by running that code with the fake models and GPUs above: a single GPU
# serves every model with TP 1 and no PP or DP, except for the (model, VRAM GB, max_model_len)
# triples that do not fit and are skipped.
SINGLE_GPU_SKIPPED = {
    (model, vram_gb, max_model_len)
    for model, vram_gbs in (
        ("qwen3.5-9b", (16,)),
        ("gemma-4-26b-a4b-fp8", (16, 24)),
        ("gemma-4-26b-a4b", (16, 24, 48)),
        ("gemma-4-31b", (16, 24)),
        ("llama-70b-awq", (16, 24)),
    )
    for vram_gb in vram_gbs
    for max_model_len in (2048, 4096, 8192)
}

# Expected (tp, pp, dp) per GPU shape (count, VRAM GB) at max_model_len 2048, in the order of
# DEFAULT_MODELS: gemma-4-e2b, qwen3.5-9b, gemma-4-26b-a4b-fp8, gemma-4-26b-a4b, gemma-4-31b, llama-70b-awq. None is a skip.
LAYOUT_TABLE = {
    (1, 16): [(1, 1, 1), None, None, None, None, None],
    (1, 24): [(1, 1, 1), (1, 1, 1), None, None, None, None],
    (2, 24): [(1, 1, 2), (1, 1, 2), (2, 1, 1), None, (2, 1, 1), (2, 1, 1)],
    (3, 16): [(1, 1, 3), (1, 3, 1), (1, 3, 1), None, (1, 3, 1), None],
    (4, 22): [(1, 1, 4), (1, 1, 4), (2, 1, 2), (4, 1, 1), (4, 1, 1), (4, 1, 1)],
    (4, 32): [(1, 1, 4), (1, 1, 4), (2, 1, 2), (4, 1, 1), (4, 1, 1), (2, 1, 2)],
    (4, 48): [(1, 1, 4), (1, 1, 4), (1, 1, 4), (2, 1, 2), (2, 1, 2), (2, 1, 2)],
    (8, 24): [(1, 1, 8), (1, 1, 8), (2, 1, 4), (4, 1, 2), (4, 1, 2), (4, 1, 2)],
    (8, 80): [(1, 1, 8), (1, 1, 8), (1, 1, 8), (1, 1, 8), (1, 1, 8), (1, 1, 8)],
    (8, 141): [(1, 1, 8), (1, 1, 8), (1, 1, 8), (1, 1, 8), (1, 1, 8), (1, 1, 8)],
    (16, 40): [(1, 1, 16), (1, 1, 16), (1, 1, 16), (2, 1, 8), (2, 1, 8), (2, 1, 8)],
}


class GpuLayoutTest(unittest.TestCase):
    """TP/PP/DP layout of GPU servers, with mocked GPUs and model configs (no network)."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ENV_KEYS + ("VLLM_GPU_MEMORY_UTILIZATION", "BENCHMARK_VLLM_WORKLOADS"):
            os.environ.pop(key, None)
        # the layout tables below were found with the flat 0.92; the size-based default has its own test
        os.environ["VLLM_GPU_MEMORY_UTILIZATION"] = "0.92"
        patcher = mock.patch.object(b, "model_metadata", fake_metadata)
        patcher.start()
        self.addCleanup(patcher.stop)

    def full_layout(
        self, spec: b.ModelSpec, gpus: int, vram_gb: float, max_model_len: int = 2048
    ) -> b.GpuLayout | None:
        with mock.patch.object(b, "gpu_info", lambda: fake_gpus(gpus, vram_gb)):
            return b.gpu_layout(spec, max_model_len)

    def layout(
        self, spec: b.ModelSpec, gpus: int, vram_gb: float, max_model_len: int = 2048
    ) -> tuple[int, int, int] | None:
        found = self.full_layout(spec, gpus, vram_gb, max_model_len)
        return (found.tp, found.pp, found.dp) if found else None

    def test_layout_table_over_the_fleet_shapes(self) -> None:
        for (gpus, vram_gb), expected in LAYOUT_TABLE.items():
            for spec, want in zip(b.DEFAULT_MODELS, expected, strict=True):
                with self.subTest(model=spec.short_name, gpus=gpus, vram_gb=vram_gb):
                    self.assertEqual(self.layout(spec, gpus, vram_gb), want)

    def test_every_layout_is_valid_and_uses_at_most_the_gpus(self) -> None:
        for spec in b.DEFAULT_MODELS:
            meta = fake_metadata(spec)
            for (gpus, vram_gb), max_model_len in itertools.product(LAYOUT_TABLE, (2048, 8192)):
                with self.subTest(model=spec.short_name, gpus=gpus, vram_gb=vram_gb):
                    found = self.full_layout(spec, gpus, vram_gb, max_model_len)
                    if max_model_len == 2048:  # the host plan checks the shortest workload
                        with mock.patch.object(
                            b, "gpu_info", return_value=fake_gpus(gpus, vram_gb)
                        ):
                            plan = b.model_host_plan(spec, "gpu")
                        supported = b.model_supported_on_mode(spec, "gpu")
                        self.assertEqual(plan["runnable"], supported and found is not None)
                    if found is None:
                        continue
                    self.assertEqual(meta.num_attention_heads % found.tp, 0)
                    self.assertEqual(meta.num_key_value_heads % found.tp, 0)
                    used = found.tp * found.pp * found.dp
                    self.assertLessEqual(used, gpus)
                    self.assertEqual(found.idle_gpus, gpus - used)
                    self.assertLess(found.idle_gpus, found.tp * found.pp)
                    with mock.patch.object(b, "gpu_info", return_value=fake_gpus(gpus, vram_gb)):
                        self.assertTrue(
                            b.gpu_layout_memory_plan(
                                spec,
                                tp=found.tp,
                                pp=found.pp,
                                dp=found.dp,
                                max_model_len=max_model_len,
                            )["fits"]
                        )

    def test_single_gpu_layout_and_command_match_the_one_gpu_rule(self) -> None:
        """One GPU: TP 1 and no PP or DP flags, as before the headroom and PP search."""
        for spec in b.DEFAULT_MODELS:
            for vram_gb in (16, 24, 48, 80):
                for max_model_len in (2048, 4096, 8192):
                    key = (spec.short_name, vram_gb, max_model_len)
                    with self.subTest(model=key[0], vram_gb=vram_gb, max_model_len=max_model_len):
                        layout = self.layout(spec, 1, vram_gb, max_model_len)
                        if key in SINGLE_GPU_SKIPPED:
                            self.assertIsNone(layout)
                            continue
                        self.assertEqual(layout, (1, 1, 1))
                        expected = [
                            "vllm", "serve", spec.model_id, "--port", str(b.VLLM_PORT),
                            "--max-model-len", str(max_model_len), "--language-model-only",
                            "--revision", spec.revision, "--tokenizer-revision", spec.revision,
                            "--tensor-parallel-size", "1",
                            "--gpu-memory-utilization", "0.92",
                        ]  # fmt: skip
                        command = self.server_command(spec, 1, vram_gb, max_model_len)
                        at = command.index("--max-num-seqs")
                        self.assertGreaterEqual(int(command[at + 1]), 1)
                        self.assertEqual(command[:at] + command[at + 2 :], expected)

    def server_launches(
        self, spec: b.ModelSpec, gpus: int, vram_gb: float, max_model_len: int
    ) -> list[tuple[list[str], dict[str, str]]]:
        """The command and environment of every vLLM process `start_server` starts."""
        with (
            mock.patch.object(b, "gpu_info", return_value=fake_gpus(gpus, vram_gb)),
            mock.patch.object(b, "Popen") as popen,
            mock.patch.object(b, "start_proxy"),
            mock.patch.object(b.os, "makedirs"),
            mock.patch.object(b.tempfile, "NamedTemporaryFile"),
        ):
            b._TUNING = None
            b.start_server(spec.model_id, "gpu", max_model_len, spec)
        return [(call.args[0], call.kwargs["env"]) for call in popen.call_args_list]

    def server_command(
        self, spec: b.ModelSpec, gpus: int, vram_gb: float, max_model_len: int
    ) -> list[str]:
        return self.server_launches(spec, gpus, vram_gb, max_model_len)[0][0]

    def test_tp_candidates_are_any_divisor_of_both_head_counts(self) -> None:
        def candidates(spec: b.ModelSpec, gpus: int) -> list[int]:
            with mock.patch.object(b, "gpu_info", lambda: fake_gpus(gpus, 80)):
                return b.gpu_tp_candidates(spec)

        self.assertEqual(candidates(SMOL, 3), [1, 3])  # 9 heads, 3 KV heads
        self.assertEqual(candidates(QWEN, 16), [1, 2])  # 14 heads, 2 KV heads
        self.assertEqual(candidates(LLAMA8, 16), [1, 2, 4, 8])
        self.assertEqual(candidates(PHI4, 16), [1, 2, 5, 10])  # 40 heads, 10 KV heads
        self.assertEqual(candidates(PHI4, 4), [1, 2])
        # The MLP width must divide too: 12 heads and 4 KV heads allow 3, a width of 100 does not.
        odd_mlp = dataclasses.replace(
            fake_metadata(SMOL), num_attention_heads=12, num_key_value_heads=12, intermediate_size=100
        )
        with (
            mock.patch.object(b, "model_metadata", lambda _spec: odd_mlp),
            mock.patch.object(b, "gpu_info", lambda: fake_gpus(6, 80)),
        ):
            self.assertEqual(b.gpu_tp_candidates(SMOL), [1, 2, 4])
        unknown = dataclasses.replace(
            fake_metadata(PHI4), num_attention_heads=None, num_key_value_heads=None
        )
        with (
            mock.patch.object(b, "model_metadata", lambda _spec: unknown),
            mock.patch.object(b, "gpu_info", lambda: fake_gpus(6, 80)),
        ):
            self.assertEqual(b.gpu_tp_candidates(b.ModelSpec("x", "x/x", 1.0)), [1])

    def test_smallest_tp_with_headroom_wins_over_one_that_barely_fits(self) -> None:
        # llama-8b on 24 GB at 8192 tokens: TP 1 fits but holds only 5 sequences.
        one_gpu = self.full_layout(LLAMA8, 1, 24, 8192)
        self.assertEqual((one_gpu.tp, one_gpu.choice), (1, "fallback"))
        self.assertLess(one_gpu.kv_headroom_sequences, b.GPU_MIN_KV_SEQUENCES)
        # With a second GPU, TP 2 leaves room for 16 sequences and is chosen.
        two_gpus = self.full_layout(LLAMA8, 2, 24, 8192)
        self.assertEqual((two_gpus.tp, two_gpus.dp, two_gpus.choice), (2, 1, "fits_well"))
        self.assertGreaterEqual(two_gpus.kv_headroom_sequences, b.GPU_MIN_KV_SEQUENCES)

    def test_phi4_on_four_32gb_gpus_uses_tp2_dp2(self) -> None:
        # 27.3 GiB of weights leave TP 1 with less than 1 sequence of room on 32 GB.
        self.assertEqual(self.layout(PHI4, 4, 32), (2, 1, 2))
        # On 80 GB it fits well on one GPU.
        self.assertEqual(self.layout(PHI4, 4, 80), (1, 1, 4))

    def test_llama8_on_four_22gb_gpus_uses_tp2_dp2(self) -> None:
        self.assertEqual(self.layout(LLAMA8, 4, 22), (2, 1, 2))

    def test_pipeline_parallelism_when_no_tp_fits(self) -> None:
        # phi-4 weights are 15 GiB per GPU with TP 2, too much for a 16 GB GPU; three
        # stages of PP fit, and the third GPU is not left idle.
        found = self.full_layout(PHI4, 3, 16)
        self.assertEqual((found.tp, found.pp, found.dp, found.idle_gpus), (1, 3, 1, 0))
        # Heads that no TP > 1 divides: the model needs 2 GPUs and gets 2 PP stages, 2 copies on 4.
        odd = (14.0, 24, 7, 7, 896)
        with mock.patch.dict(MODEL_CONFIGS, {SMOL.model_id: odd}):
            self.assertEqual(self.layout(SMOL, 4, 12), (1, 2, 2))
            self.assertEqual(self.layout(SMOL, 4, 40), (1, 1, 4))

    def test_tp_alone_beats_pp_when_it_fits_barely(self) -> None:
        # phi-4 at 8192 tokens on 2 x 24 GB: TP 2 fits with 8 sequences, PP 2 would too.
        found = self.full_layout(PHI4, 2, 24, 8192)
        self.assertEqual((found.tp, found.pp, found.choice), (2, 1, "fallback"))

    def test_layouts_that_use_every_gpu_come_first(self) -> None:
        # phi-4 at 8192 tokens on 8 x 24 GB: TP 5 fits well but leaves 3 GPUs idle, TP 2 x PP 2
        # uses all 8 GPUs as two replicas.
        found = self.full_layout(PHI4, 8, 24, 8192)
        self.assertEqual((found.tp, found.pp, found.dp, found.idle_gpus), (2, 2, 2, 0))
        self.assertEqual(found.choice, "fits_well")
        # llama-8b on 3 x 16 GB: TP 2 would idle a GPU, PP 3 does not.
        self.assertEqual(self.layout(LLAMA8, 3, 16), (1, 3, 1))

    def test_idle_gpus_are_recorded_and_logged(self) -> None:
        os.environ["BENCHMARK_VLLM_GPU_TP"] = "3"
        found = self.full_layout(SMOL, 8, 80)
        self.assertEqual((found.tp, found.dp, found.idle_gpus), (3, 2, 2))
        with self.assertLogs(b.logger, "WARNING") as logs:
            cmd = self.server_command(SMOL, 8, 80, 2048)
        self.assertIn("2 of 8 GPUs stay idle", logs.output[0])
        self.assertEqual(len(self.server_launches(SMOL, 8, 80, 2048)), 2)

    def test_pipeline_stage_memory_counts_uneven_layers_and_embeddings(self) -> None:
        with mock.patch.object(b, "gpu_info", lambda: fake_gpus(8, 80)):
            # No pipeline parallelism: the weights divide by the TP size, plus 10 %.
            self.assertAlmostEqual(b.worker_weights_gb(PHI4, tp=2, pp=1), 27.3 * 1.10 / 2)
            self.assertEqual(b.pp_layer_share(PHI4, 1), 1.0)
            # gemma-2b (26 layers, tied 256000 x 2304 embedding of 1.10 GiB) on 3 stages: the heaviest
            # stage has 9 layers and the embedding, 2.4 GiB, not 4.9 / 3 = 1.6.
            gemma = b.worker_weights_gb(GEMMA, tp=1, pp=3) / 1.10
            self.assertAlmostEqual(gemma, 2.41, places=2)
            # llama-70b (80 layers, untied 1.96 GiB embedding and head each) on 8 stages.
            llama = b.worker_weights_gb(LLAMA70, tp=1, pp=8) / 1.10
            self.assertAlmostEqual(llama, (39.0 - 3.92) * 10 / 80 + 3.92, places=1)
            self.assertGreater(llama, 39.0 / 8)
            # KV: ceil(32 / 3) = 11 of the 32 layers.
            self.assertAlmostEqual(b.pp_layer_share(LLAMA8, 3), 11 / 32)

    def test_layout_that_fits_no_gpu_keeps_the_one_gpu_per_replica_fallback(self) -> None:
        with mock.patch.object(b, "gpu_info", lambda: fake_gpus(4, 8)):
            phi = b.gpu_server_layout(PHI4)
        self.assertEqual((phi.tp, phi.pp, phi.dp, phi.choice), (1, 1, 1, "none_fits"))

    def test_default_context_is_the_largest_workload(self) -> None:
        # 4 x 32 GB: llama-70b needs tensor parallelism 2 at 2048 tokens, but the shared server's 8192 needs 4.
        with mock.patch.object(b, "gpu_info", lambda: fake_gpus(4, 32)):
            self.assertEqual(b.gpu_layout(LLAMA70, 2048).tp, 2)
            self.assertEqual(b.gpu_layout(LLAMA70).tp, 4)

    def test_env_override_that_changes_the_layout_is_marked(self) -> None:
        with mock.patch.object(b, "gpu_info", lambda: fake_gpus(8, 80)):
            os.environ["BENCHMARK_VLLM_GPU_DP"] = "8"
            self.assertEqual(b.gpu_layout(SMOL).choice, "fits_well")
            os.environ["BENCHMARK_VLLM_GPU_DP"] = "2"
            found = b.gpu_layout(SMOL)
            self.assertEqual((found.dp, found.choice), (2, "override"))

    def test_small_models_run_one_copy_per_gpu(self) -> None:
        self.assertEqual(self.layout(SMOL, 8, 80), (1, 1, 8))  # 9 heads: the old rule gave TP 3
        self.assertEqual(self.layout(QWEN, 8, 80), (1, 1, 8))  # 14 heads: the old rule gave TP 7

    def test_model_that_fits_no_layout_is_skipped(self) -> None:
        gpu = fake_gpus(4, 8)
        with mock.patch.object(b, "gpu_info", lambda: gpu):
            self.assertIsNone(b.gpu_layout(PHI4))
            plan = b.model_host_plan(PHI4, "gpu")
        self.assertFalse(plan["runnable"])
        self.assertIn("footprint", plan["reason"])

    def test_env_overrides(self) -> None:
        with mock.patch.object(b, "gpu_info", lambda: fake_gpus(8, 80)):
            os.environ["BENCHMARK_VLLM_GPU_TP"] = "2"
            found = b.gpu_layout(SMOL)
            self.assertEqual((found.tp, found.pp, found.dp, found.choice), (2, 1, 4, "override"))
            os.environ["BENCHMARK_VLLM_GPU_DP"] = "1"
            found = b.gpu_layout(SMOL)
            self.assertEqual((found.tp, found.dp, found.idle_gpus), (2, 1, 6))
            os.environ.pop("BENCHMARK_VLLM_GPU_TP")
            self.assertEqual((b.gpu_layout(SMOL).tp, b.gpu_layout(SMOL).dp), (1, 1))

    def test_tp_override_above_gpu_count_warns(self) -> None:
        os.environ["BENCHMARK_VLLM_GPU_TP"] = "16"
        with (
            mock.patch.object(b, "gpu_info", return_value=fake_gpus(8, 80)),
            self.assertLogs(b.logger, "WARNING") as logs,
        ):
            found = b.gpu_layout(SMOL)
            self.assertEqual((found.tp, found.dp), (16, 1))
        self.assertIn("exceeds the GPU count", logs.output[0])

    def test_server_command_passes_the_layout(self) -> None:
        launches = self.server_launches(QWEN, 8, 80, 2048)
        self.assertEqual(len(launches), 8)
        cmd = launches[0][0]
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "1")
        self.assertNotIn("--pipeline-parallel-size", cmd)
        launches = self.server_launches(PHI4, 8, 24, 8192)
        self.assertEqual(len(launches), 2)
        cmd = launches[0][0]
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(cmd[cmd.index("--pipeline-parallel-size") + 1], "2")
        for cmd, _ in launches:  # no vLLM data parallelism: the replicas are independent servers
            self.assertNotIn("--data-parallel-size", cmd)

    def test_replicas_are_independent_servers_on_their_own_gpus_and_ports(self) -> None:
        launches = self.server_launches(LLAMA8, 4, 24, 2048)  # tp 1, 4 replicas
        self.assertEqual(len(launches), 4)
        for replica, (cmd, env) in enumerate(launches):
            self.assertEqual(cmd[cmd.index("--port") + 1], str(b.VLLM_PORT + 1 + replica))
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], str(replica))
            self.assertTrue(env["VLLM_CACHE_ROOT"].endswith(f"replica-{replica}"))
        launches = self.server_launches(PHI4, 8, 24, 8192)  # tp 2 x pp 2 per replica
        self.assertEqual([env["CUDA_VISIBLE_DEVICES"] for _, env in launches], ["0,1,2,3", "4,5,6,7"])

    def test_a_single_replica_serves_directly_on_the_public_port(self) -> None:
        (cmd, env), = self.server_launches(QWEN, 1, 80, 2048)
        self.assertEqual(cmd[cmd.index("--port") + 1], str(b.VLLM_PORT))
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)

    def test_result_rows_say_how_the_layout_was_chosen(self) -> None:
        found = self.full_layout(PHI4, 4, 32)
        self.assertEqual(found.choice, "fits_well")
        self.assertGreaterEqual(found.kv_headroom_sequences, b.GPU_MIN_KV_SEQUENCES)
        self.assertEqual(self.full_layout(LLAMA8, 1, 24, 8192).choice, "fallback")
        os.environ["BENCHMARK_VLLM_GPU_TP"] = "1"
        self.assertEqual(self.full_layout(LLAMA8, 4, 24).choice, "override")

    def test_gpu_load_never_exceeds_what_the_server_batches(self) -> None:
        """A long context caps max_num_seqs by memory; the client sends no more than the replicas take."""
        with (
            mock.patch.object(b, "gpu_info", return_value=fake_gpus(2, 80)),
            mock.patch.object(b, "host_profile", lambda: b.HostProfile(48, 256.0, 250.0)),
            mock.patch.object(b, "max_sequences_for_layout", return_value=5),
        ):
            tuning = b.compute_tuning("gpu", SMOL, chat_budget(), max_model_len=2048)
        self.assertEqual(tuning.max_num_seqs, 5)
        self.assertEqual(tuning.max_concurrency % 5, 0)
        self.assertLessEqual(tuning.max_concurrency, 5 * 2)

    def test_load_covers_every_dp_replica(self) -> None:
        tunings = {}
        for gpus in (1, 8):
            with (
                mock.patch.object(b, "gpu_info", return_value=fake_gpus(gpus, 80)),
                mock.patch.object(b, "host_profile", lambda: b.HostProfile(8, 64.0, 60.0)),
            ):
                tunings[gpus] = b.compute_tuning("gpu", SMOL, chat_budget(), max_model_len=2048)
        self.assertEqual(tunings[8].max_concurrency, 8 * tunings[1].max_concurrency)
        with (
            mock.patch.dict(os.environ, {"GUIDELLM__MAX_CONCURRENCY": "50"}),
            mock.patch.object(b, "gpu_info", return_value=fake_gpus(8, 80)),
            mock.patch.object(b, "host_profile", lambda: b.HostProfile(8, 64.0, 60.0)),
        ):
            tuning = b.compute_tuning("gpu", SMOL, chat_budget(), max_model_len=2048)
        self.assertEqual(tuning.max_concurrency, 50)

    def test_default_models_and_the_probe_are_selected_by_short_name_or_id(self) -> None:
        for spec in [*b.DEFAULT_MODELS, b.PROBE_MODEL]:
            for name in (spec.short_name, spec.model_id):
                with mock.patch.object(b.cli_args, "models", [name]):
                    self.assertEqual(b.requested_models(), [spec])

    def test_every_checkpoint_is_one_model(self) -> None:
        ids = [spec.model_id for spec in b.DEFAULT_MODELS]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertNotEqual(GEMMA26FP8.model_id, GEMMA26.model_id)

    def test_models_run_on_the_host_types_of_the_lineup(self) -> None:
        with mock.patch.object(b.cli_args, "models", None):
            self.assertEqual(
                [s.short_name for s in b.models_to_run("cpu")], ["gemma-4-e2b", "gemma-4-26b-a4b"]
            )
            self.assertEqual(
                [s.short_name for s in b.models_to_run("gpu")],
                ["qwen3.5-9b", "gemma-4-26b-a4b-fp8", "gemma-4-31b", "llama-70b-awq"],
            )

    def test_awq_model_uses_tensor_parallelism(self) -> None:
        self.assertEqual(self.layout(AWQ70, 4, 32), (2, 1, 2))
        self.assertEqual(self.layout(AWQ70, 4, 24), (4, 1, 1))

    def test_memory_fraction_keeps_a_fixed_headroom_on_small_gpus(self) -> None:
        # torch's total memory in GiB: L4/A10G 22.5, RTX PRO 4500 31.9, L40S 45.0, H100 79.6
        os.environ.pop("VLLM_GPU_MEMORY_UTILIZATION")
        for vram_gib, want in ((22.04, 0.86), (22.5, 0.86), (31.86, 0.90), (45.0, 0.92), (79.6, 0.92), (4.0, 0.5)):
            with mock.patch.object(b, "gpu_info", lambda v=vram_gib: fake_gpus(4, v)):
                self.assertEqual(b.gpu_memory_utilization(LLAMA8), want)
        os.environ["VLLM_GPU_MEMORY_UTILIZATION"] = "0.92"
        with mock.patch.object(b, "gpu_info", lambda: fake_gpus(4, 22.5)):
            self.assertEqual(b.gpu_memory_utilization(LLAMA8), 0.92)

    def test_default_memory_fraction_changes_a_layout_that_the_pinned_one_keeps(self) -> None:
        # gemma-2b at 8192 tokens on two 22.5 GiB GPUs: two replicas at 0.92, tensor parallelism at 0.86
        self.assertEqual(self.layout(GEMMA, 2, 22.5, 8192), (1, 1, 2))
        os.environ.pop("VLLM_GPU_MEMORY_UTILIZATION")
        self.assertEqual(self.layout(GEMMA, 2, 22.5, 8192), (2, 1, 1))

    def test_memory_fraction_without_a_gpu_is_the_cap(self) -> None:
        with mock.patch.object(b, "gpu_info", lambda: fake_gpus(0, 0)):
            self.assertEqual(b.gpu_memory_utilization(LLAMA8), 0.92)

    def test_awq_model_runs_on_gpus_only(self) -> None:
        self.assertFalse(b.model_supported_on_mode(AWQ70, "cpu"))
        self.assertTrue(b.model_supported_on_mode(AWQ70, "gpu"))


def slow_tuning(**changes: object) -> b.BenchmarkTuning:
    with (
        mock.patch.object(b, "gpu_info", return_value=fake_gpus(1, 80)),
        mock.patch.object(b, "host_profile", lambda: b.HostProfile(96, 512.0, 500.0)),
    ):
        tuning = b.compute_tuning("gpu", SMOL, chat_budget(), max_model_len=2048)
    return dataclasses.replace(tuning, **changes)


class LoadedLatencyTest(unittest.TestCase):
    """Stages are long enough for a request under full load to finish inside one."""

    def test_fast_model_keeps_its_stages(self) -> None:
        tuning = slow_tuning(sweep_size=6, max_seconds_per_strategy=40)
        fitted = b.fit_stage_to_latency(tuning, 6.0)  # 5 x 6 s = 30 s fits in 40 s
        self.assertEqual(
            dataclasses.replace(fitted, probe_latency_sec=None), tuning
        )
        self.assertEqual(fitted.probe_latency_sec, 6.0)
        self.assertEqual(fitted.as_dict()["probe_latency_sec"], 6.0)

    def test_slow_model_gets_longer_stages_and_a_shorter_sweep(self) -> None:
        tuning = slow_tuning(sweep_size=6, max_seconds_per_strategy=40, per_run_budget_sec=240)
        fitted = b.fit_stage_to_latency(tuning, 15)  # 75 s stages: 3 x 75 s fit in 240 s
        self.assertEqual((fitted.sweep_size, fitted.max_seconds_per_strategy), (3, 75))

    def test_two_stages_may_exceed_the_budget_up_to_the_hard_cap(self) -> None:
        tuning = slow_tuning(sweep_size=6, max_seconds_per_strategy=40, per_run_budget_sec=240)
        fitted = b.fit_stage_to_latency(tuning, 28)  # 140 s stages: 2 x 140 s exceed 240 s
        self.assertEqual((fitted.sweep_size, fitted.max_seconds_per_strategy), (2, 140))
        fitted = b.fit_stage_to_latency(tuning, 400)
        self.assertEqual(fitted.sweep_size, 2)
        self.assertEqual(fitted.max_seconds_per_strategy, b.BUDGET_HARD_MAX_PER_RUN_SEC // 2)

    def test_tuning_version_and_record(self) -> None:
        self.assertEqual(b.TUNING_VERSION, 13)
        self.assertNotIn("probe_latency_sec", slow_tuning().as_dict())

    def test_probe_sends_one_request_per_slot_and_returns_wall_time(self) -> None:
        seen = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"{}"

        def fake_urlopen(request, timeout):
            seen.append(json.loads(request.data))
            return Resp()

        with mock.patch.object(b, "urlopen", fake_urlopen):
            latency = b.probe_loaded_latency(LLAMA70, b.WORKLOADS[0], 6)
        self.assertGreaterEqual(latency, 0)
        self.assertEqual(len(seen), 6)
        self.assertEqual({r["max_tokens"] for r in seen}, {128})
        self.assertEqual(len({r["prompt"] for r in seen}), 6)

    def probe_with(self, error: BaseException) -> float | None:
        def broken(request, timeout):
            raise error

        with mock.patch.object(b, "urlopen", broken):
            return b.probe_loaded_latency(LLAMA70, b.WORKLOADS[0], 2)

    def test_probe_timeout_counts_as_the_timeout(self) -> None:
        self.assertEqual(self.probe_with(TimeoutError()), b.LATENCY_PROBE_TIMEOUT_SEC)

    def test_other_probe_failures_give_none(self) -> None:
        self.assertIsNone(self.probe_with(b.URLError("refused")))
        self.assertIsNone(self.probe_with(http.client.IncompleteRead(b"")))  # not an OSError
        self.assertIsNone(self.probe_with(http.client.BadStatusLine("")))
        self.assertIsNone(self.probe_with(ValueError("bad")))

    def run_sweeps(self, mode: str, tuning: b.BenchmarkTuning, latency: float | None = 30.0):
        seen = []
        with (
            mock.patch.object(b, "probe_loaded_latency", return_value=latency) as probe,
            mock.patch.object(b, "gpu_data_parallel_size", return_value=2),
            mock.patch.object(b, "run_guidellm", lambda *args: seen.append(args[-1]) or None),
        ):
            b._run_guidellm_sweeps(LLAMA70, b.WORKLOADS[0], mode, tuning, b.monotonic())
        return probe, seen

    def test_sweeps_probe_with_every_replica_slot_and_use_the_fitted_tuning(self) -> None:
        tuning = slow_tuning(sweep_size=6, max_seconds_per_strategy=40, max_num_seqs=10)
        probe, seen = self.run_sweeps("gpu", tuning)
        probe.assert_called_once_with(LLAMA70, b.WORKLOADS[0], 20)
        self.assertEqual((seen[0].sweep_size, seen[0].max_seconds_per_strategy), (2, 150))

    def test_sweeps_probe_a_cpu_server_with_every_replica_slot(self) -> None:
        tuning = slow_tuning(sweep_size=6, max_seconds_per_strategy=40, max_num_seqs=10)
        with mock.patch.object(b, "cpu_data_parallel_size", return_value=3):
            probe, seen = self.run_sweeps("cpu", tuning)
        probe.assert_called_once_with(LLAMA70, b.WORKLOADS[0], 30)
        self.assertEqual((seen[0].sweep_size, seen[0].max_seconds_per_strategy), (2, 150))

    def test_sweeps_skip_the_probe_without_autoconfig(self) -> None:
        tuning = dataclasses.replace(slow_tuning(sweep_size=6, max_seconds_per_strategy=40), autoconfig=False)
        for mode in ("cpu", "gpu"):
            probe, seen = self.run_sweeps(mode, tuning)
            probe.assert_not_called()
            self.assertEqual(seen, [tuning])

    def test_sweeps_keep_the_tuning_when_the_probe_fails(self) -> None:
        tuning = slow_tuning(sweep_size=6, max_seconds_per_strategy=40)
        probe, seen = self.run_sweeps("gpu", tuning, latency=None)
        self.assertEqual(seen, [tuning])

    def test_explicit_sweep_size_is_kept(self) -> None:
        tuning = slow_tuning(sweep_size=6, max_seconds_per_strategy=40, per_run_budget_sec=240)
        with mock.patch.dict(os.environ, {"GUIDELLM_SWEEP_SIZE": "6"}):
            fitted = b.fit_stage_to_latency(tuning, 28)
        self.assertEqual((fitted.sweep_size, fitted.max_seconds_per_strategy), (6, 100))  # 600 // 6

    def test_a_capped_stage_sends_less_load_only_when_asked(self) -> None:
        tuning = slow_tuning(sweep_size=2, max_seconds_per_strategy=100, per_run_budget_sec=240, max_concurrency=48)
        kept = b.fit_stage_to_latency(tuning, 250)  # needs 1250 s, capped at 300
        self.assertEqual((kept.max_seconds_per_strategy, kept.max_concurrency), (300, 48))
        scaled = b.fit_stage_to_latency(tuning, 250, scale_load=True)
        self.assertEqual((scaled.max_seconds_per_strategy, scaled.max_concurrency), (300, 11))  # 48 * 300 // 1250
        # a stage that is long enough keeps the load
        fits = b.fit_stage_to_latency(tuning, 40, scale_load=True)  # needs 200 s
        self.assertEqual((fits.max_seconds_per_strategy, fits.max_concurrency), (200, 48))
        with mock.patch.dict(os.environ, {"GUIDELLM__MAX_CONCURRENCY": "40"}):
            self.assertEqual(b.fit_stage_to_latency(tuning, 250, scale_load=True).max_concurrency, 48)

    def test_stages_never_get_shorter_than_they_were(self) -> None:
        tuning = slow_tuning(sweep_size=2, max_seconds_per_strategy=400, per_run_budget_sec=900)
        fitted = b.fit_stage_to_latency(tuning, 400)  # needs 2000 s: capped at 300, the stage stays 400
        self.assertEqual((fitted.sweep_size, fitted.max_seconds_per_strategy), (2, 400))


class StopServerTest(unittest.TestCase):
    def test_stop_waits_until_the_whole_process_group_is_gone(self) -> None:
        proc = mock.Mock(pid=4242)
        # the group is seen twice before it is gone
        with (
            mock.patch.object(b.os, "killpg") as killpg,
            mock.patch.object(b, "_process_group_exists", side_effect=[True, True, False]),
            mock.patch.object(b, "sleep") as sleep,
            mock.patch.object(b, "log_server_output"),
        ):
            b.stop_server(b.VllmServer(procs=[proc], ports=[b.VLLM_PORT]))
        killpg.assert_called_once_with(4242, b.signal.SIGTERM)
        self.assertEqual(sleep.call_count, 2)

    def test_stop_waits_for_every_replica_with_one_timeout(self) -> None:
        procs = [mock.Mock(pid=pid) for pid in (11, 22, 33)]
        alive = {11: 2, 22: 0, 33: 1}  # checks that still see the group

        def exists(pgid: int) -> bool:
            alive[pgid] -= 1
            return alive[pgid] >= 0

        with (
            mock.patch.object(b.os, "killpg"),
            mock.patch.object(b, "_process_group_exists", exists),
            mock.patch.object(b, "sleep") as sleep,
            mock.patch.object(b, "log_server_output"),
        ):
            b.stop_server(b.VllmServer(procs=procs, ports=[8001, 8002, 8003]))
        self.assertEqual(sleep.call_count, 2)  # the groups are waited for together, not one after the other
        for proc in procs:
            proc.wait.assert_called_once()

    def test_zombies_do_not_keep_a_process_group_alive(self) -> None:
        def process(pid: int, status: str) -> mock.Mock:
            return mock.Mock(pid=pid, info={"status": status})

        procs = [process(1, b.STATUS_ZOMBIE), process(2, "sleeping")]
        with (
            mock.patch.object(b, "process_iter", return_value=procs),
            mock.patch.object(b.os, "getpgid", return_value=77),
        ):
            self.assertTrue(b._process_group_exists(77))
            self.assertFalse(b._process_group_exists(78))
            procs.pop()
            self.assertFalse(b._process_group_exists(77))


class ReplicaServerTest(unittest.TestCase):
    """The replicas of one model: health, failure and the proxy in front of them."""

    def test_the_server_is_healthy_only_when_every_replica_is(self) -> None:
        server = b.VllmServer(procs=[mock.Mock(), mock.Mock()], ports=[8001, 8002])
        for proc in server.procs:
            proc.poll.return_value = None
        answers = {"http://127.0.0.1:8001/health": True, "http://127.0.0.1:8002/health": False}
        with (
            mock.patch.object(b, "_is_healthy", side_effect=lambda url: answers[url]),
            mock.patch.object(b, "sleep"),
            mock.patch.object(b, "monotonic", side_effect=[0, 1, 2, 3, 100]),
        ):
            self.assertFalse(b.wait_for_health(10, server))
        answers["http://127.0.0.1:8002/health"] = True
        with mock.patch.object(b, "_is_healthy", side_effect=lambda url: answers[url]):
            self.assertTrue(b.wait_for_health(10, server))

    def test_one_replica_that_exits_fails_the_whole_server(self) -> None:
        healthy, dead = mock.Mock(returncode=None), mock.Mock(returncode=1)
        healthy.poll.return_value = None
        dead.poll.return_value = 1
        server = b.VllmServer(procs=[healthy, dead], ports=[8001, 8002])
        with (
            mock.patch.object(b, "_is_healthy", return_value=True),
            self.assertLogs(b.logger, "WARNING"),
        ):
            self.assertFalse(b.wait_for_health(10, server))

    def test_the_run_log_keeps_a_bounded_part_of_each_replicas_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vllm-serve-0.log"
            lines = [f"INFO line {i}" for i in range(500)]
            lines.insert(100, 'INFO:     127.0.0.1:5 - "POST /v1/completions HTTP/1.1" 200 OK')
            path.write_text("\n".join(lines))
            with (
                mock.patch.object(b, "_SERVER_LOG_PATHS", [path]),
                self.assertLogs(b.logger, "INFO") as logs,
            ):
                b.log_server_output()
        self.assertEqual(len(logs.output), b.SERVER_LOG_LINES + 1)
        self.assertTrue(logs.output[0].endswith("vllm[0] INFO line 0"))
        self.assertTrue(logs.output[-1].endswith("INFO line 499"))
        self.assertFalse(any("POST" in line for line in logs.output))

    def test_a_failure_is_reported_for_the_replica_that_exited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            healthy, failed = Path(tmp) / "0.log", Path(tmp) / "1.log"
            healthy.write_text("INFO weights loaded\nRuntimeError: from the healthy replica? no\n")
            failed.write_text("INFO start\nValueError: GPU 3 is busy\n")
            procs = [mock.Mock(returncode=None), mock.Mock(returncode=1)]
            procs[0].poll.return_value = None
            procs[1].poll.return_value = 1
            server = b.VllmServer(procs=procs, ports=[8001, 8002])
            with (
                mock.patch.object(b, "_SERVER_LOG_PATHS", [healthy, failed]),
                self.assertLogs(b.logger, "ERROR") as logs,
            ):
                b.log_server_start_failure("gpu", QWEN, server=server)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("replica 1", logs.output[0])
            self.assertIn("GPU 3 is busy", logs.output[0])
            self.assertIn("exit_code=1", logs.output[0])
            self.assertNotIn("healthy replica", logs.output[0])
            procs[1].poll.return_value = None  # a timeout: no replica exited, all are reported
            with (
                mock.patch.object(b, "_SERVER_LOG_PATHS", [healthy, failed]),
                self.assertLogs(b.logger, "ERROR") as logs,
            ):
                b.log_server_start_failure("gpu", QWEN, server=server)
            self.assertEqual(len(logs.output), 2)

    def test_the_run_log_keeps_error_responses(self) -> None:
        noise = b._SERVER_LOG_NOISE_RE
        self.assertTrue(noise.search('INFO:     127.0.0.1:5 - "POST /v1/completions HTTP/1.1" 200 OK'))
        self.assertFalse(noise.search('INFO:     127.0.0.1:5 - "POST /v1/completions HTTP/1.1" 500 Internal Server Error'))
        self.assertFalse(noise.search('INFO:     127.0.0.1:5 - "POST /v1/completions HTTP/1.1" 400 Bad Request'))

    def test_the_proxy_streams_and_balances_over_the_replicas(self) -> None:
        hits: list[int] = []

        def handler(index: int) -> type:
            class Handler(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def do_POST(self) -> None:
                    body = self.rfile.read(int(self.headers["Content-Length"]))
                    hits.append(index)
                    time.sleep(0.3)  # in flight long enough for the next requests to see it
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for part in (b"data: one\n\n", body, b"data: [DONE]\n\n"):
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
                    self.wfile.write(b"0\r\n\r\n")

                def log_message(self, *args: object) -> None:
                    pass

            return Handler

        payload = b'{"prompt": "x"}'
        bodies: list[tuple[int, bytes]] = []

        def post(port: int) -> None:
            conn = http.client.HTTPConnection("127.0.0.1", port)
            conn.request("POST", "/v1/completions", payload)
            response = conn.getresponse()
            bodies.append((response.status, response.read()))
            conn.close()

        with proxied_replicas([handler(0), handler(1)]) as (port, _):
            clients = [threading.Thread(target=post, args=(port,)) for _ in range(4)]
            for client in clients:
                client.start()
            for client in clients:
                client.join()
        self.assertEqual(bodies, [(200, b"data: one\n\n" + payload + b"data: [DONE]\n\n")] * 4)
        self.assertEqual(sorted(hits), [0, 0, 1, 1])  # the fewest in flight gets the next request

    def test_a_client_that_leaves_aborts_the_request_in_the_replica(self) -> None:
        """Waiting for the response and streaming: the replica sees the connection close at once."""
        closed = threading.Event()
        started = threading.Event()

        def make(stream: bool) -> type:
            class Replica(socketserver.BaseRequestHandler):
                def handle(self) -> None:
                    self.request.recv(65536)  # the request
                    started.set()
                    try:
                        if not stream:
                            self.request.recv(1)  # a slow model: no response; this returns when the proxy hangs up
                        else:
                            self.request.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                            while True:  # one token per 20 ms, until the writes fail
                                time.sleep(0.02)
                                self.request.sendall(b"6\r\ndata: \r\n")
                    except OSError:
                        pass
                    closed.set()

            return Replica

        for stream in (False, True):
            closed.clear()
            started.clear()
            with proxied_replicas([make(stream)], tcp=True) as (port, _):
                client = socket.create_connection(("127.0.0.1", port))
                client.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
                self.assertTrue(started.wait(5))
                client.close()
                self.assertTrue(closed.wait(2), f"the replica did not see the client leave (stream={stream})")

    def test_a_dead_replica_gets_no_requests_and_failures_are_502(self) -> None:
        hits: list[int] = []

        class Replica(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                hits.append(1)
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args: object) -> None:
                pass

        def status(port: int) -> int:
            conn = http.client.HTTPConnection("127.0.0.1", port)
            conn.request("POST", "/v1/completions", b"{}")
            code = conn.getresponse().status
            conn.close()
            return code

        with proxied_replicas([Replica, Replica]) as (port, procs):
            procs[0].poll.return_value = 1  # replica 0 crashed: its port refuses at once
            self.assertEqual([status(port) for _ in range(3)], [200, 200, 200])
            self.assertEqual(len(hits), 3)
            procs[1].poll.return_value = 1
            self.assertEqual(status(port), 502)  # no replica is running
        with proxied_replicas([Replica, Replica], closed_ports=True) as (port, _):
            self.assertEqual(status(port), 502)  # connection refused before any response

    def test_a_replica_that_dies_mid_response_gives_the_client_an_error(self) -> None:
        class Replica(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.recv(65536)
                self.request.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n6\r\ndata: \r\n")
                # the process dies: the connection closes before the last chunk

        with proxied_replicas([Replica], tcp=True) as (port, _):
            conn = http.client.HTTPConnection("127.0.0.1", port)
            conn.request("POST", "/v1/completions", b"{}")
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            with self.assertRaises(http.client.IncompleteRead):
                response.read()
            conn.close()

    def test_a_replica_that_closes_without_a_response_gives_502(self) -> None:
        class Replica(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.recv(65536)

        with proxied_replicas([Replica], tcp=True) as (port, _):
            conn = http.client.HTTPConnection("127.0.0.1", port)
            conn.request("POST", "/v1/completions", b"{}")
            self.assertEqual(conn.getresponse().status, 502)
            conn.close()

    def test_the_proxy_serves_connections_above_file_descriptor_1023(self) -> None:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard != resource.RLIM_INFINITY and hard < 1300:
            self.skipTest("the file descriptor limit is below 1300")
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 1300), hard))
        spare = [os.open(os.devnull, os.O_RDONLY) for _ in range(1100)]  # the next descriptors are above 1023
        try:
            class Replica(http.server.BaseHTTPRequestHandler):
                def do_POST(self) -> None:
                    self.rfile.read(int(self.headers["Content-Length"]))
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"ok")

                def log_message(self, *args: object) -> None:
                    pass

            with proxied_replicas([Replica]) as (port, _):
                conn = http.client.HTTPConnection("127.0.0.1", port)
                conn.request("POST", "/v1/completions", b"{}")
                response = conn.getresponse()
                self.assertEqual((response.status, response.read()), (200, b"ok"))
                conn.close()
        finally:
            for fd in spare:
                os.close(fd)
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

    def test_a_chunked_request_body_is_refused(self) -> None:
        with proxied_replicas([http.server.BaseHTTPRequestHandler]) as (port, _):
            conn = http.client.HTTPConnection("127.0.0.1", port)
            conn.request("POST", "/", b"2\r\n{}\r\n0\r\n\r\n", {"Transfer-Encoding": "chunked"})
            self.assertEqual(conn.getresponse().status, 411)
            conn.close()


@contextlib.contextmanager
def proxied_replicas(handlers: list[type], tcp: bool = False, closed_ports: bool = False):
    """Fake replica servers on free ports with the proxy in front; yields (proxy port, replica processes)."""
    servers = []
    for handler in handlers:
        server_class = socketserver.ThreadingTCPServer if tcp else http.server.ThreadingHTTPServer
        server_class.daemon_threads = True
        server_class.allow_reuse_address = True
        server = server_class(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
    ports = [server.server_address[1] for server in servers]
    if closed_ports:
        for server in servers:
            server.shutdown()
            server.server_close()
    procs = [mock.Mock(**{"poll.return_value": None}) for _ in servers]
    with mock.patch.object(b, "VLLM_PORT", 0):
        proxy = b.start_proxy(ports, procs)
    try:
        yield proxy.server_address[1], procs
    finally:
        proxy.shutdown()
        proxy.server_close()
        for server in servers:
            if not closed_ports:
                server.shutdown()
                server.server_close()


class ExitCodeTest(unittest.TestCase):
    """Exit code of main() when the only model's server fails or the ladder stops."""

    def run_main(self, result: str, keep_models: bool) -> int | None:
        env = {"BENCHMARK_VLLM_KEEP_MODELS": "1"} if keep_models else {}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(b.cli_args, "version", False),
            mock.patch.object(b.cli_args, "plan_only", False),
            mock.patch.object(b.cli_args, "probe_only", False),
            mock.patch.object(b, "log_cpu_details"),
            mock.patch.object(b, "detect_mode", return_value="gpu"),
            mock.patch.object(b.shutil, "which", return_value="/bin/guidellm"),
            mock.patch.object(b, "check_gpu_compat"),
            mock.patch.object(b, "disk_usage", return_value=mock.Mock(free=1e12)),
            mock.patch.object(b, "autoconfig_enabled", return_value=False),
            mock.patch.object(b, "models_to_run", return_value=[SMOL]),
            mock.patch.object(b, "model_fits", return_value=True),
            mock.patch.object(b, "model_fits_disk", return_value=True),
            mock.patch.object(b, "remove_model_cache"),
            mock.patch.object(b, "run_model", return_value=result),
            self.assertRaises(SystemExit) as raised,
        ):
            b.main()
        return raised.exception.code

    def test_unhealthy_server_exits_1_for_a_controller_subtask(self) -> None:
        self.assertEqual(self.run_main(b.MODEL_UNHEALTHY, keep_models=True), 1)

    def test_slow_model_exits_3_for_a_controller_subtask(self) -> None:
        self.assertEqual(self.run_main(b.MODEL_STOP, keep_models=True), b.EXIT_STOP_LADDER)

    def test_standalone_unhealthy_server_keeps_exit_1_without_rows(self) -> None:
        self.assertEqual(self.run_main(b.MODEL_UNHEALTHY, keep_models=False), 1)


if __name__ == "__main__":
    unittest.main()