import argparse
import json
import os
import statistics
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import torch
import torch.distributed as dist


@dataclass
class PrimitiveResult:
    primitive: str
    tensor_size: int
    dtype: str
    num_elements: int
    message_bytes: int
    iterations: int
    warmup: int
    latencies_ms: List[float] = field(default_factory=list)
    avg_latency_ms: float = 0.0
    min_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    std_latency_ms: float = 0.0
    throughput_gbps: float = 0.0
    alg_bandwidth_gbs: float = 0.0
    bus_bandwidth_gbs: float = 0.0
    error_count: int = 0
    errors: List[str] = field(default_factory=list)

    def compute_stats(self):
        if not self.latencies_ms:
            return
        self.avg_latency_ms = statistics.mean(self.latencies_ms)
        self.min_latency_ms = min(self.latencies_ms)
        self.max_latency_ms = max(self.latencies_ms)
        self.std_latency_ms = statistics.stdev(self.latencies_ms) if len(self.latencies_ms) > 1 else 0.0
        sorted_lat = sorted(self.latencies_ms)
        n = len(sorted_lat)
        self.p50_latency_ms = sorted_lat[int(n * 0.50)]
        self.p95_latency_ms = sorted_lat[int(n * 0.95)] if n > 1 else sorted_lat[-1]
        self.p99_latency_ms = sorted_lat[int(n * 0.99)] if n > 1 else sorted_lat[-1]

        avg_sec = self.avg_latency_ms / 1000.0
        if avg_sec > 0:
            self.alg_bandwidth_gbs = (self.message_bytes / (1024 ** 3)) / avg_sec
            self.throughput_gbps = self.alg_bandwidth_gbs * 8
            world_size = dist.get_world_size() if dist.is_initialized() else 1
            if world_size > 1 and self.primitive in ("all_reduce", "reduce_scatter", "all_gather", "all_to_all"):
                bus_factor = 2.0 * (world_size - 1) / world_size
            else:
                bus_factor = 1.0
            self.bus_bandwidth_gbs = self.alg_bandwidth_gbs * bus_factor


class HCCLStressTest:
    SUPPORTED_PRIMITIVES = [
        "all_reduce", "all_gather", "reduce_scatter", "broadcast",
        "reduce", "all_to_all", "send_recv", "barrier",
    ]
    SUPPORTED_DTYPES = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "int32": torch.int32,
        "int8": torch.int8,
    }
    DTYPE_BYTES = {
        "fp32": 4, "fp16": 2, "bf16": 2, "int32": 4, "int8": 1,
    }

    def __init__(
        self,
        primitives: Optional[List[str]] = None,
        tensor_sizes: Optional[List[int]] = None,
        dtype: str = "fp32",
        iterations: int = 100,
        warmup: int = 10,
        backend: str = "hccl",
        device_type: str = "npu",
    ):
        self.primitives = primitives or self.SUPPORTED_PRIMITIVES
        self.tensor_sizes = tensor_sizes or [1024, 65536, 1048576, 16777216]
        self.dtype_name = dtype
        self.dtype = self.SUPPORTED_DTYPES.get(dtype, torch.float32)
        self.dtype_size = self.DTYPE_BYTES.get(dtype, 4)
        self.iterations = iterations
        self.warmup = warmup
        self.backend = backend
        self.device_type = device_type
        self.results: List[PrimitiveResult] = []

        self._init_distributed()

    def _init_distributed(self):
        if not dist.is_initialized():
            dist.init_process_group(backend=self.backend, init_method="env://")
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))

        if self.device_type == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.set_device(self.local_rank)
            self.device = torch.device(f"npu:{self.local_rank}")
        elif torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            self.device = torch.device("cpu")

    def _make_tensor(self, num_elements: int) -> torch.Tensor:
        return torch.randn(num_elements, dtype=self.dtype, device=self.device)

    def _sync_and_time(self, func, *args, **kwargs) -> float:
        if self.device_type == "npu" and hasattr(torch, "npu"):
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()
        func(*args, **kwargs)

        if self.device_type == "npu" and hasattr(torch, "npu"):
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

        return (time.perf_counter() - start) * 1000.0

    def _run_primitive(self, primitive: str, num_elements: int) -> PrimitiveResult:
        msg_bytes = num_elements * self.dtype_size
        result = PrimitiveResult(
            primitive=primitive,
            tensor_size=num_elements,
            dtype=self.dtype_name,
            num_elements=num_elements,
            message_bytes=msg_bytes,
            iterations=self.iterations,
            warmup=self.warmup,
        )

        try:
            for _ in range(self.warmup):
                self._execute_primitive(primitive, num_elements)
            dist.barrier()

            for i in range(self.iterations):
                try:
                    latency = self._timed_execute(primitive, num_elements)
                    result.latencies_ms.append(latency)
                except Exception as e:
                    result.error_count += 1
                    result.errors.append(f"iter {i}: {str(e)}")
                    if result.error_count > self.iterations * 0.1:
                        break

        except Exception as e:
            result.error_count += 1
            result.errors.append(f"setup: {str(e)}")

        result.compute_stats()
        return result

    def _execute_primitive(self, primitive: str, num_elements: int):
        tensor = self._make_tensor(num_elements)
        if primitive == "all_reduce":
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        elif primitive == "all_gather":
            gather_list = [torch.zeros_like(tensor) for _ in range(self.world_size)]
            dist.all_gather(gather_list, tensor)
        elif primitive == "reduce_scatter":
            input_list = [self._make_tensor(num_elements // self.world_size) for _ in range(self.world_size)]
            output = torch.zeros(num_elements // self.world_size, dtype=self.dtype, device=self.device)
            dist.reduce_scatter(output, input_list)
        elif primitive == "broadcast":
            dist.broadcast(tensor, src=0)
        elif primitive == "reduce":
            dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM)
        elif primitive == "all_to_all":
            input_list = [self._make_tensor(num_elements // self.world_size) for _ in range(self.world_size)]
            output_list = [torch.zeros(num_elements // self.world_size, dtype=self.dtype, device=self.device)
                           for _ in range(self.world_size)]
            dist.all_to_all(output_list, input_list)
        elif primitive == "send_recv":
            if self.rank == 0:
                dist.send(tensor, dst=1 % self.world_size)
            elif self.rank == 1:
                dist.recv(tensor, src=0)
        elif primitive == "barrier":
            dist.barrier()

    def _timed_execute(self, primitive: str, num_elements: int) -> float:
        tensor = self._make_tensor(num_elements)

        if primitive == "all_reduce":
            return self._sync_and_time(dist.all_reduce, tensor, op=dist.ReduceOp.SUM)
        elif primitive == "all_gather":
            gather_list = [torch.zeros_like(tensor) for _ in range(self.world_size)]
            return self._sync_and_time(dist.all_gather, gather_list, tensor)
        elif primitive == "reduce_scatter":
            input_list = [self._make_tensor(num_elements // self.world_size) for _ in range(self.world_size)]
            output = torch.zeros(num_elements // self.world_size, dtype=self.dtype, device=self.device)
            return self._sync_and_time(dist.reduce_scatter, output, input_list)
        elif primitive == "broadcast":
            return self._sync_and_time(dist.broadcast, tensor, 0)
        elif primitive == "reduce":
            return self._sync_and_time(dist.reduce, tensor, 0, dist.ReduceOp.SUM)
        elif primitive == "all_to_all":
            input_list = [self._make_tensor(num_elements // self.world_size) for _ in range(self.world_size)]
            output_list = [torch.zeros(num_elements // self.world_size, dtype=self.dtype, device=self.device)
                           for _ in range(self.world_size)]
            return self._sync_and_time(dist.all_to_all, output_list, input_list)
        elif primitive == "send_recv":
            return self._timed_send_recv(tensor)
        elif primitive == "barrier":
            return self._sync_and_time(dist.barrier)
        return 0.0

    def _timed_send_recv(self, tensor: torch.Tensor) -> float:
        if self.world_size < 2:
            return 0.0
        if self.rank == 0:
            return self._sync_and_time(dist.send, tensor, 1)
        elif self.rank == 1:
            return self._sync_and_time(dist.recv, tensor, 0)
        else:
            dist.barrier()
            return 0.0

    def run(self) -> List[PrimitiveResult]:
        self.results = []
        if self.rank == 0:
            print(f"{'=' * 70}")
            print(f"HCCL Stress Test")
            print(f"  World Size : {self.world_size}")
            print(f"  Backend    : {self.backend}")
            print(f"  Device     : {self.device}")
            print(f"  Dtype      : {self.dtype_name}")
            print(f"  Iterations : {self.iterations}")
            print(f"  Warmup     : {self.warmup}")
            print(f"{'=' * 70}")

        for primitive in self.primitives:
            if primitive == "send_recv" and self.world_size < 2:
                continue
            if primitive == "reduce_scatter" or primitive == "all_to_all":
                valid_sizes = [s for s in self.tensor_sizes if s % self.world_size == 0]
            else:
                valid_sizes = self.tensor_sizes

            for size in valid_sizes:
                if self.rank == 0:
                    msg_mb = size * self.dtype_size / (1024 * 1024)
                    print(f"\n[{primitive}] size={size} ({msg_mb:.2f} MB) ...", end=" ", flush=True)

                result = self._run_primitive(primitive, size)
                self.results.append(result)

                if self.rank == 0:
                    if result.error_count > 0:
                        print(f"ERRORS={result.error_count}")
                    else:
                        print(f"avg={result.avg_latency_ms:.3f}ms  "
                              f"p50={result.p50_latency_ms:.3f}ms  "
                              f"p99={result.p99_latency_ms:.3f}ms  "
                              f"bw={result.alg_bandwidth_gbs:.2f} GB/s")

        dist.barrier()
        return self.results

    def report(self, output_path: Optional[str] = None) -> str:
        if self.rank != 0:
            return ""

        lines = []
        lines.append(f"\n{'=' * 100}")
        lines.append(f"{'HCCL Stress Test Report':^100}")
        lines.append(f"{'=' * 100}")
        header = (f"{'Primitive':<16} {'Size':>10} {'Msg(MB)':>10} "
                  f"{'Avg(ms)':>10} {'Min(ms)':>10} {'Max(ms)':>10} "
                  f"{'P50(ms)':>10} {'P95(ms)':>10} {'P99(ms)':>10} "
                  f"{'Std(ms)':>10} {'BW(GB/s)':>10} {'Err':>5}")
        lines.append(header)
        lines.append("-" * 100)

        for r in self.results:
            msg_mb = r.message_bytes / (1024 * 1024)
            line = (f"{r.primitive:<16} {r.num_elements:>10} {msg_mb:>10.2f} "
                    f"{r.avg_latency_ms:>10.3f} {r.min_latency_ms:>10.3f} {r.max_latency_ms:>10.3f} "
                    f"{r.p50_latency_ms:>10.3f} {r.p95_latency_ms:>10.3f} {r.p99_latency_ms:>10.3f} "
                    f"{r.std_latency_ms:>10.3f} {r.alg_bandwidth_gbs:>10.2f} {r.error_count:>5}")
            lines.append(line)

        lines.append(f"{'=' * 100}")
        report_text = "\n".join(lines)
        print(report_text)

        if output_path:
            report_data = {
                "config": {
                    "world_size": self.world_size,
                    "backend": self.backend,
                    "dtype": self.dtype_name,
                    "iterations": self.iterations,
                    "warmup": self.warmup,
                },
                "results": [],
            }
            for r in self.results:
                d = asdict(r)
                d.pop("latencies_ms", None)
                report_data["results"].append(d)
            with open(output_path, "w") as f:
                json.dump(report_data, f, indent=2)
            print(f"\nReport saved to: {output_path}")

        return report_text

    def cleanup(self):
        if dist.is_initialized():
            dist.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser(description="HCCL Communication Primitives Stress Test")
    parser.add_argument(
        "--primitives", nargs="+", default=None,
        choices=HCCLStressTest.SUPPORTED_PRIMITIVES,
        help="primitives to test (default: all)",
    )
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=None,
        help="tensor sizes in number of elements (default: 1K 64K 1M 16M)",
    )
    parser.add_argument(
        "--dtype", type=str, default="fp32",
        choices=list(HCCLStressTest.SUPPORTED_DTYPES.keys()),
        help="data type (default: fp32)",
    )
    parser.add_argument("--iterations", type=int, default=100, help="number of iterations (default: 100)")
    parser.add_argument("--warmup", type=int, default=10, help="warmup iterations (default: 10)")
    parser.add_argument("--backend", type=str, default="hccl", help="distributed backend (default: hccl)")
    parser.add_argument("--device", type=str, default="npu", choices=["npu", "cuda", "cpu"])
    parser.add_argument("--output", type=str, default=None, help="output JSON file path")
    parser.add_argument("--local_rank", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)

    tester = HCCLStressTest(
        primitives=args.primitives,
        tensor_sizes=args.sizes,
        dtype=args.dtype,
        iterations=args.iterations,
        warmup=args.warmup,
        backend=args.backend,
        device_type=args.device,
    )

    try:
        tester.run()
        tester.report(output_path=args.output)
    finally:
        tester.cleanup()


if __name__ == "__main__":
    main()
