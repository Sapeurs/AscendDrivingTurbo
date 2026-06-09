import subprocess
import os

# 全局缓存变量
_NPU_AVAILABLE = None
_CUDA_AVAILABLE = None

def is_cuda_available():
    global _CUDA_AVAILABLE
    return _CUDA_AVAILABLE

def is_npu_available():
    global _NPU_AVAILABLE
    return _NPU_AVAILABLE

def cuda_available_check():
    """Check if CUDA is available with caching"""
    global _CUDA_AVAILABLE
    try:
        import torch
        #Step1:Basic availability from PyTorch
        if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
            _CUDA_AVAILABLE = False
            return _CUDA_AVAILABLE
        
        #Step2: Run nvidia-smi to verify actual hardware exists
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader,nounits'],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                text=True,
                timeout=5
            )
            _CUDA_AVAILABLE = bool(result.stdout.strip())
            return _CUDA_AVAILABLE
        except Exception:
            pass
        
        _CUDA_AVAILABLE = False
        return _CUDA_AVAILABLE
    except Exception:
        _CUDA_AVAILABLE = False
        return _CUDA_AVAILABLE
    
def npu_available_check():
    """Check if NPU is available(Huawei Ascend) with caching"""
    global _NPU_AVAILABLE
    try:
        import torch
        #Step1:Check if PyTorch has .npu module and it's available
        if not (hasattr(torch, 'npu') and torch.npu.is_available()):
            _NPU_AVAILABLE = False
            return _NPU_AVAILABLE
        
        #Step2: Secondary check by verifying presence of Huawei driver
        result = subprocess.run(['lsmod'], stdout=subprocess.PIPE,text=True,timeout=5)
        if 'drv_hisi_hpre' in result.stdout or 'hisi_hpre' in result.stdout:
            _NPU_AVAILABLE = True
            return _NPU_AVAILABLE
        
        #Check for device nodes
        if any(fname.startswith('davinci') for fname in os.listdir('/dev')):
            _NPU_AVAILABLE = True
            return _NPU_AVAILABLE
        
        #Try npu-smi command
        try:
            subprocess.run(
                ['npu-smi', 'info'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=5
            )
            _NPU_AVAILABLE = True
            return _NPU_AVAILABLE
        except Exception:
            pass
        
        _NPU_AVAILABLE = False
        return _NPU_AVAILABLE
    except Exception:
        _NPU_AVAILABLE = False
        return _NPU_AVAILABLE

def init_device_check():
    cuda_available_check()
    npu_available_check()

    is_npu = is_npu_available()
    is_gpu = is_cuda_available()

    if (is_npu is None) or (is_gpu is None):
        raise RuntimeError("npu and gpu device check failed")
    if (not is_gpu) and (not is_npu):
        raise RuntimeError("this device is not on npu and not on gpu, please check your device")
    print("NPU Available:", is_npu_available())
    print("CUDA Available:",is_cuda_available())