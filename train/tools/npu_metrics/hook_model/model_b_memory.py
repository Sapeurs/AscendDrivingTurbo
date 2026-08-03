import torch
import time
import threading
import gc
import random


def detect_npu_devices():
    """检测所有可用的NPU设备列表"""
    devices = []
    device_count = torch.npu.device_count() if hasattr(torch.npu, 'device_count') else 1
    for i in range(device_count):
        devices.append(('npu', i))
    return devices


class _SingleDeviceMemoryStress:
    """单设备显存资源占用（内部类）

    核心策略：
    1. 基于空闲显存计算目标，占用指定比例的空闲显存
    2. 渐进式分配张量，避免一次性分配导致OOM
    3. 混合FP16/FP32/INT8多种数据类型分配
    4. 多流并行轻量级计算，保持AI CORE活跃
    5. 定期访问张量保持内存活跃，检测显存下降自动补充
    """
    
    def __init__(self, device_type, device_index, target_ratio, safety_margin, chunk_size_mb):
        self.device_type = device_type
        self.device_index = device_index
        self.device_str = '%s:%d' % (device_type, device_index)
        
        self.target_ratio = target_ratio
        self.safety_margin = safety_margin
        self.chunk_size = chunk_size_mb * 1024 * 1024
        
        self.allocated_tensors = []
        self.compute_streams = []
        
        self.running = False
        self.target_bytes = 0
        
        self._init_compute_kernels()
        
        self.memory_info = self._get_memory_info()
        print("[Model B] 设备 %s 显存信息: total=%.2fGB free=%.2fGB" % (
            self.device_str, 
            self.memory_info['total_bytes']/1024**3,
            self.memory_info['free_bytes']/1024**3
        ))
    
    def _init_compute_kernels(self):
        """初始化轻量级计算核，用于保持AI CORE活跃"""
        num_streams = 2
        for _ in range(num_streams):
            self.compute_streams.append(torch.npu.Stream(device=self.device_index))
    
    def _get_memory_info(self):
        """获取NPU显存信息"""
        info = {
            'total_bytes': 0,
            'free_bytes': 0,
            'used_bytes': 0
        }
        
        result = torch.npu.mem_get_info(self.device_index)
        if result and len(result) >= 2:
            free, total = result
            info['total_bytes'] = total
            info['free_bytes'] = free
            info['used_bytes'] = total - free
        
        return info
    
    def _get_current_allocated(self):
        """获取当前已分配的显存字节数"""
        return torch.npu.memory_allocated(self.device_index)
    
    def _get_current_free(self):
        """获取当前可用显存"""
        free, _ = torch.npu.mem_get_info(self.device_index)
        return free
    
    def _synchronize(self):
        """设备同步"""
        torch.npu.synchronize(self.device_index)
    
    def _allocate_chunk(self, size_bytes):
        """分配一个显存块"""
        dtype_choice = random.random()
        
        if dtype_choice < 0.7:
            dtype = torch.float16
            element_size = 2
        elif dtype_choice < 0.9:
            dtype = torch.float32
            element_size = 4
        else:
            dtype = torch.int8
            element_size = 1
        
        num_elements = size_bytes // element_size
        
        if num_elements < 1024:
            num_elements = 1024
        
        shape_choice = random.random()
        if shape_choice < 0.3:
            b = random.randint(1, 8)
            c = random.randint(32, 256)
            h = random.randint(16, 64)
            w = num_elements // (b * c * h)
            if w < 4:
                w = 4
            shape = (b, c, h, w)
        elif shape_choice < 0.6:
            dim = int(num_elements ** 0.5)
            if dim < 1:
                dim = 32
            shape = (dim, max(1, num_elements // dim))
        else:
            shape = (num_elements,)
        
        try:
            if dtype in [torch.float16, torch.float32]:
                tensor = torch.randn(shape, dtype=dtype, device=self.device_str)
            else:
                tensor = torch.randint(-128, 127, shape, dtype=dtype, device=self.device_str)
            return tensor
        except RuntimeError as e:
            err_msg = str(e).lower()
            if "out of memory" in err_msg or "oom" in err_msg:
                return None
            raise e
    
    def allocate_memory(self):
        """执行显存分配 - 占用目标比例的空闲显存"""
        print("[Model B] 设备 %s 开始分配显存，目标占用空闲显存比例: %.1f%%" % (
            self.device_str, self.target_ratio*100))
        
        self.memory_info = self._get_memory_info()
        # 基于空闲显存计算目标，默认占用全部空闲显存
        self.target_bytes = int(self.memory_info['free_bytes'] * self.target_ratio)
        
        allocated_so_far = 0
        chunk_count = 0
        
        while allocated_so_far < self.target_bytes and self.running:
            remaining = self.target_bytes - allocated_so_far
            current_chunk = min(self.chunk_size, remaining)
            
            current_free = self._get_current_free()
            min_free = int(self.memory_info['total_bytes'] * self.safety_margin)
            if current_free - current_chunk < min_free:
                print("[Model B] 设备 %s 达到安全边界" % self.device_str)
                break
            
            tensor = self._allocate_chunk(current_chunk)
            if tensor is not None:
                self.allocated_tensors.append(tensor)
                allocated_so_far += tensor.element_size() * tensor.nelement()
                chunk_count += 1
                
                if chunk_count % 50 == 0:
                    current_allocated = self._get_current_allocated()
                    total = self.memory_info['total_bytes']
                    usage_ratio = current_allocated / float(total) if total > 0 else 0
                    print("[Model B] 设备 %s 已分配 %d 块，当前占用: %.1f%%" % (
                        self.device_str, chunk_count, usage_ratio*100))
                    self._synchronize()
            else:
                if self.chunk_size > 1024 * 1024:
                    self.chunk_size = self.chunk_size // 2
                else:
                    print("[Model B] 设备 %s 无法继续分配显存" % self.device_str)
                    break
        
        final_allocated = self._get_current_allocated()
        total = self.memory_info['total_bytes']
        final_ratio = final_allocated / float(total) if total > 0 else 0
        
        print("[Model B] 设备 %s 显存分配完成！实际占用: %.2f GB (%.1f%%)" % (
            self.device_str, final_allocated/1024**3, final_ratio*100))
        
        return True
    
    def _keep_alive_compute(self):
        """轻量级计算保持AI CORE活跃"""
        if not self.compute_streams or not self.allocated_tensors:
            return
        
        for stream in self.compute_streams:
            with torch.npu.stream(stream):
                idx = random.randint(0, len(self.allocated_tensors)-1)
                t = self.allocated_tensors[idx]
                if t.dtype in [torch.float16, torch.float32]:
                    if t.dim() >= 2:
                        _ = torch.matmul(t, t.transpose(-1, -2))
                    else:
                        _ = t * 1.0001
    
    def _keep_alive_operations(self):
        """保持张量活跃"""
        with torch.no_grad():
            for t in self.allocated_tensors:
                if t.dtype in [torch.float16, torch.float32]:
                    t.mul_(1.0)
    
    def _top_up_memory(self):
        """补充分配显存"""
        current_allocated = self._get_current_allocated()
        bytes_needed = self.target_bytes - current_allocated
        if bytes_needed > self.chunk_size:
            tensor = self._allocate_chunk(min(self.chunk_size * 4, bytes_needed))
            if tensor is not None:
                self.allocated_tensors.append(tensor)
    
    def release_memory(self):
        """释放显存"""
        self.allocated_tensors.clear()
        self.compute_streams.clear()
        
        gc.collect()
        torch.npu.empty_cache()


class MemoryStressModel:
    """
    模型B：NPU显存资源占用模型（多卡版本）
    
    设计原理：
    1. 自动检测所有可用的NPU卡
    2. 为每张卡独立分配显存，按目标比例占满空闲显存（默认100%）
    3. 通过多流并行轻量级计算，保持每张卡的所有AI CORE活跃
    4. 使用独立线程管理每张卡，确保并行分配和保持
    5. 支持渐进式分配避免OOM
    """
    
    def __init__(self, target_usage_ratio=1.0, safety_margin=0.02, chunk_size_mb=64):
        self.target_ratio = target_usage_ratio
        self.safety_margin = safety_margin
        self.running = False
        self.threads = []
        self.device_stressors = []
        self.stop_event = threading.Event()
        
        self.devices = detect_npu_devices()
        
        print("[Model B] 检测到 %d 个NPU设备: %s" % (
            len(self.devices),
            ', '.join(['npu:%d' % i for _, i in self.devices])
        ))
        
        for dtype, didx in self.devices:
            stressor = _SingleDeviceMemoryStress(
                dtype, didx, target_usage_ratio, safety_margin, chunk_size_mb
            )
            self.device_stressors.append(stressor)
    
    def _device_thread_func(self, stressor):
        """单设备线程函数"""
        try:
            stressor.running = True
            stressor.allocate_memory()
            
            while not self.stop_event.is_set():
                time.sleep(2.0)
                
                stressor._keep_alive_operations()
                stressor._keep_alive_compute()
                
                current_allocated = stressor._get_current_allocated()
                total = stressor.memory_info['total_bytes']
                ratio = current_allocated / float(total) if total > 0 else 0
                
                print("[Model B] 设备 %s 运行中... 占用: %.2fGB (%.1f%%)" % (
                    stressor.device_str, current_allocated/1024**3, ratio*100))
                
                if ratio < self.target_ratio * 0.85:
                    stressor._top_up_memory()
                    
        except Exception as e:
            print("[Model B] 设备 %s 发生错误: %s" % (stressor.device_str, str(e)))
        finally:
            stressor.running = False
    
    def start(self, duration=None):
        """启动显存占用"""
        self.running = True
        self.stop_event.clear()
        
        print("[Model B] 开始在 %d 个NPU上分配显存..." % len(self.device_stressors))
        
        for stressor in self.device_stressors:
            t = threading.Thread(target=self._device_thread_func, args=(stressor,), daemon=True)
            t.start()
            self.threads.append(t)
        
        start_time = time.time()
        
        try:
            if duration is not None:
                while time.time() - start_time < duration and not self.stop_event.is_set():
                    time.sleep(1.0)
                self.stop()
            else:
                while not self.stop_event.is_set():
                    time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[Model B] 收到停止信号")
            self.stop()
        finally:
            for t in self.threads:
                t.join(timeout=5.0)
            
            print("[Model B] 正在释放所有设备显存...")
            for stressor in self.device_stressors:
                stressor.release_memory()
            
            total_time = time.time() - start_time
            print("[Model B] 测试结束，总运行时间: %.2f秒" % total_time)
    
    def stop(self):
        """停止显存占用"""
        self.stop_event.set()
        for stressor in self.device_stressors:
            stressor.running = False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='模型B：NPU显存资源占用测试')
    parser.add_argument('--ratio', type=float, default=0.90, help='目标显存占用比例 (0.0-1.0)，默认0.90即90%')
    parser.add_argument('--duration', type=float, default=None, help='运行时长（秒），不指定则持续运行')
    
    args = parser.parse_args()
    
    model = MemoryStressModel(
        target_usage_ratio=args.ratio,
    )
    
    print("="*60)
    print("NPU显存资源占用测试启动")
    print("目标空闲显存占用: %.1f%%" % (args.ratio*100))
    print("设备数量: %d" % len(model.devices))
    print("="*60)
    
    model.start(duration=args.duration)
