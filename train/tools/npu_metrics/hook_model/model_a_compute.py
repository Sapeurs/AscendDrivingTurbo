import torch
import time
import gc


def detect_npu_devices():
    """检测所有可用的NPU设备列表"""
    devices = []
    device_count = torch.npu.device_count() if hasattr(torch.npu, 'device_count') else 1
    for i in range(device_count):
        devices.append(('npu', i))
    return devices


class _SingleDeviceComputeStress:
    """单设备计算资源占用 - 极致计算密度 + 极致显存节省

    核心策略：
    1. 使用 torch.no_grad() 不保存任何中间激活，显存占用最小化
    2. 使用FP16大矩阵乘法（GEMM），NPU Cube Core最优精度，计算密度最高
    3. 矩阵乘法计算量 O(n^3)，仅需 O(n^2) 显存，计算/显存比极高
    4. 预分配矩阵，反复循环计算，不产生新的显存分配
    5. 8流并行交错提交，保持NPU硬件队列满，覆盖全部AI Core
    """

    def __init__(self, device_type, device_index, matrix_size=4096):
        self.device_type = device_type
        self.device_index = device_index
        self.device_str = '%s:%d' % (device_type, device_index)

        self.matrix_size = matrix_size
        self.num_streams = 8
        self.streams = []
        self.matrices_a = []
        self.matrices_b = []
        self.matrices_c = []

        torch.npu.set_device(device_index)

        with torch.no_grad():
            for _ in range(self.num_streams):
                self.streams.append(torch.npu.Stream(device=device_index))
                self.matrices_a.append(torch.randn(self.matrix_size, self.matrix_size, dtype=torch.float16, device=self.device_str))
                self.matrices_b.append(torch.randn(self.matrix_size, self.matrix_size, dtype=torch.float16, device=self.device_str))
                self.matrices_c.append(torch.empty(self.matrix_size, self.matrix_size, dtype=torch.float16, device=self.device_str))

        approx_mem = 3 * self.matrix_size * self.matrix_size * 2 * self.num_streams
        print("[Model A] 设备 %s 初始化: streams=%d, 矩阵大小=%dx%d(fp16), 预估显存≈%.1fMB" % (
            self.device_str, self.num_streams, self.matrix_size, self.matrix_size,
            approx_mem / 1024**2
        ))

    def _synchronize(self):
        torch.npu.synchronize(self.device_index)

    def _submit_batch(self, stream_idx, num_gemm):
        stream = self.streams[stream_idx]
        a = self.matrices_a[stream_idx]
        b = self.matrices_b[stream_idx]
        c = self.matrices_c[stream_idx]

        try:
            with torch.no_grad():
                with torch.npu.stream(stream):
                    for _ in range(num_gemm):
                        torch.matmul(a, b, out=c)
            return True
        except RuntimeError as e:
            err_msg = str(e).lower()
            if "out of memory" in err_msg or "oom" in err_msg:
                if self.matrix_size > 512:
                    self.matrix_size = self.matrix_size // 2
                    self._recreate_matrices()
                    print("[Model A] 设备 %s OOM，降低矩阵大小至: %dx%d" % (self.device_str, self.matrix_size, self.matrix_size))
                else:
                    self._synchronize()
                    gc.collect()
                return False
            raise e

    def _recreate_matrices(self):
        with torch.no_grad():
            for i in range(len(self.matrices_a)):
                self.matrices_a[i] = torch.randn(self.matrix_size, self.matrix_size, dtype=torch.float16, device=self.device_str)
                self.matrices_b[i] = torch.randn(self.matrix_size, self.matrix_size, dtype=torch.float16, device=self.device_str)
                self.matrices_c[i] = torch.empty(self.matrix_size, self.matrix_size, dtype=torch.float16, device=self.device_str)

    def run(self, stop_event, duration=None):
        device_total_iters = 0
        last_print_time = time.time()
        last_print_iters = 0
        start_time = time.time()

        print("[Model A] 设备 %s 开始计算资源占用" % self.device_str)

        while not stop_event.is_set():
            for stream_idx in range(self.num_streams):
                self._submit_batch(stream_idx, 512)

            device_total_iters += self.num_streams * 512

            current_time = time.time()
            if current_time - last_print_time >= 5.0:
                iters_diff = device_total_iters - last_print_iters
                time_diff = current_time - last_print_time
                iters_per_sec = iters_diff / time_diff if time_diff > 0 else 0
                gops = iters_per_sec * 2 * (self.matrix_size ** 3) / 1e9
                print("[Model A] 设备 %s 运行中... %.2f GEMM/s, 估算算力: %.2f TFLOPS" % (
                    self.device_str, iters_per_sec, gops / 1000))
                last_print_time = current_time
                last_print_iters = device_total_iters

            if duration is not None and current_time - start_time >= duration:
                break

        try:
            self._synchronize()
        except Exception:
            pass
        print("[Model A] 设备 %s 计算结束" % self.device_str)


def _per_device_worker(device_index, matrix_size, duration):
    """spawn子进程入口：每个子进程独占一张NPU，主进程直接运行stressor"""
    try:
        import threading
        torch.npu.set_device(device_index)
        stressor = _SingleDeviceComputeStress('npu', device_index, matrix_size)
        stop_event = threading.Event()
        stressor.run(stop_event, duration)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print("[Model A] 设备 npu:%d 发生错误: %s" % (device_index, str(e)))
        import traceback
        traceback.print_exc()


class ComputeStressModel:
    """
    模型A：NPU计算资源占用模型

    设计原理：
    1. FP16大矩阵乘法(GEMM)，NPU Cube Core最优精度，计算密度最高
    2. 全程 torch.no_grad()，显存占用恒定且极小
    3. 预分配矩阵，循环中不分配新显存
    4. 8流并行交错提交，保持NPU硬件队列满，显存占用低
    5. 多卡时使用spawn独立进程（规避fork NPU上下文损坏），单卡时主进程直接运行
    """

    def __init__(self, matrix_size=4096):
        self.matrix_size = matrix_size
        self.devices = detect_npu_devices()
        self.processes = []

        print("[Model A] 检测到 %d 个NPU设备: %s" % (
            len(self.devices),
            ', '.join(['npu:%d' % i for _, i in self.devices])
        ))

    def start(self, duration=None):
        import multiprocessing as mp
        import threading

        print("[Model A] 开始在 %d 个NPU上启动计算资源占用..." % len(self.devices))
        print("[Model A] 策略: FP16 GEMM(4096) + 8流交错提交 + no_grad，计算密度拉满")

        if len(self.devices) == 1:
            stressor = _SingleDeviceComputeStress('npu', self.devices[0][1], self.matrix_size)
            stop_event = threading.Event()
            try:
                stressor.run(stop_event, duration)
            except KeyboardInterrupt:
                print("\n[Model A] 收到停止信号")
                stop_event.set()
        else:
            ctx = mp.get_context('spawn')
            for dtype, didx in self.devices:
                p = ctx.Process(
                    target=_per_device_worker,
                    args=(didx, self.matrix_size, duration),
                    daemon=False
                )
                p.start()
                self.processes.append(p)

            try:
                for p in self.processes:
                    p.join()
            except KeyboardInterrupt:
                print("\n[Model A] 收到停止信号")
                for p in self.processes:
                    if p.is_alive():
                        p.terminate()
                for p in self.processes:
                    p.join(timeout=10)

        print("[Model A] 测试结束")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='模型A：NPU计算资源占用')
    parser.add_argument('--duration', type=float, default=None, help='运行时长（秒），不指定则持续运行')

    args = parser.parse_args()

    torch.set_num_threads(1)

    model = ComputeStressModel()

    print("="*60)
    print("NPU计算资源占用启动")
    print("设备数量: %d" % len(model.devices))
    print("="*60)

    model.start(duration=args.duration)
