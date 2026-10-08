# 算子开发项目

这是一个基于Ascend CANN的算子开发项目模板，用于快速创建和添加新的自定义算子。

## 项目结构

```
Project/
├── CMakeLists.txt              # 主CMake配置文件
├── cmake/
│   ├── config.cmake           # 编译配置
│   ├── func.cmake             # CMake函数
│   └── intf.cmake             # 接口配置
├── include/
│   ├── csrc/
│   │   ├── functions.h        # 算子函数声明（添加新算子时更新）
│   │   ├── common.h           # 公共工具
│   │   ├── OpApiCommon.h      # OpApi通用定义
│   │   └── utils.h            # 工具函数
│   ├── ge/
│   │   └── utils.h            # GE工具
│   ├── log/
│   │   └── log.h              # 日志
│   └── onnx/
│       └── common.h           # ONNX通用定义
├── kernels/
│   ├── CMakeLists.txt         # 算子编译配置（自动扫描）
│   ├── template_op/           # 算子模板示例
│   │   ├── op_host/           # Host侧实现
│   │   │   ├── template_op.cpp
│   │   │   └── template_op_tiling.h
│   │   └── op_kernel/         # Kernel侧实现
│   │       └── template_op.cpp
│   └── common/                # 公共算子代码（可选）
├── kernel/                    # Kernel编译输出目录
└── mx_driving/
    ├── __init__.py
    ├── csrc/
    │   ├── CMakeLists.txt     # Python扩展编译配置
    │   └── pybind.cpp         # Python绑定
    ├── ops/                   # Python算子接口
    ├── modules/               # 自定义模块
    ├── dataset/               # 数据集
    └── patcher/               # 补丁
```

## 快速开始

### 1. 环境准备

确保已安装以下依赖：
- Ascend CANN Toolkit
- Python 3.8+
- CMake 3.19+
- GCC/G++ 7.3+

### 2. 编译项目

```bash
# 阶段0：编译算子共享库
cmake -B build -DBUILD_STAGE=0 -DASCEND_COMPUTE_UNIT=910b
cmake --build build

# 阶段1：生成算子proto和tiling
cmake -B build -DBUILD_STAGE=1 -DASCEND_COMPUTE_UNIT=910b
cmake --build build

# 阶段2：编译Python扩展
cmake -B build -DBUILD_STAGE=2
cmake --build build

# 阶段3：编译Python扩展
python setup.py bdist_wheel
```

### 3. 完整编译和出包
```bash
bash build.sh
```
## 添加新算子

### 步骤1：创建算子目录结构

在 `kernels/` 目录下创建新的算子文件夹：

```bash
mkdir -p kernels/your_operator/op_host
mkdir -p kernels/your_operator/op_kernel
```

### 步骤2：实现Host侧代码

在 `op_host/` 目录下创建两个文件：

**your_operator_tiling.h** - Tiling数据结构：
```cpp
#ifndef YOUR_OPERATOR_TILING_H_
#define YOUR_OPERATOR_TILING_H_

#include "tiling/tiling.h"

namespace optiling {
struct YourOperatorTilingData {
    int32_t core_data;
    int32_t core_used;
    // 添加其他tiling参数...
    
    void SaveToBuffer(uint8_t* buffer, uint32_t buffer_size) const;
    uint32_t GetDataSize() const;
};
}

#endif
```

**your_operator.cpp** - 算子注册和Tiling：
```cpp
#include "your_operator_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    // 实现tiling逻辑
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class YourOperator : public OpDef {
public:
    explicit YourOperator(const char* name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT});
        this->SetInferShape(ge::InferShape);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(YourOperator);
}
```

### 步骤3：实现Kernel侧代码

在 `op_kernel/` 目录下创建实现文件：

**your_operator.cpp**：
```cpp
#include "kernel_operator.h"
#include "your_operator_tiling.h"

using namespace AscendC;

class YourOperatorKernel {
public:
    __aicore__ inline void Init(...) { /* 初始化 */ }
    __aicore__ inline void Process() { /* 核心计算逻辑 */ }
};

extern "C" __global__ __aicore__ void your_operator_kernel_impl(...) {
    YourOperatorKernel op;
    op.Init(...);
    op.Process();
}
```

### 步骤4：添加Python接口（可选）

在 `mx_driving/ops/` 目录下创建Python接口：

**your_operator.py**：
```python
import torch
from ._C import your_operator_c_func

def your_operator(input_tensor, param):
    """Your operator Python interface"""
    return your_operator_c_func(input_tensor, param)
```

### 步骤5：更新头文件

在 `include/csrc/functions.h` 中添加函数声明：
```cpp
at::Tensor your_operator(const at::Tensor &input, int32_t param);
```

### 步骤6：重新编译

```bash
cmake --build build
```

## 算子模板说明

`kernels/template_op/` 目录包含一个完整的算子模板：

- **op_host/template_op.cpp**: Host侧实现，包含Tiling函数和算子注册
- **op_host/template_op_tiling.h**: Tiling数据结构定义
- **op_kernel/template_op.cpp**: Kernel侧实现，使用AscendC API

可以直接复制此模板并修改为你的算子。

## 编译选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| BUILD_STAGE | 编译阶段 (0/1/2) | 0 |
| ASCEND_COMPUTE_UNIT | 算力单元 | 910b |
| USE_ARCH35 | 使用A5架构实现 | OFF |
| ENABLE_BINARY_PACKAGE | 启用二进制包 | ON |

## 常见问题

### 1. 编译失败：找不到CANN路径
确保环境变量 `ASCEND_AICPU_PATH` 或 `ASCEND_TOOLKIT_HOME` 已正确设置。

### 2. 编译失败：找不到Python
确保已安装Python开发包：
```bash
# Ubuntu
sudo apt-get install python3-dev

# CentOS
sudo yum install python3-devel
```

### 3. 算子未生效
确保重新编译所有阶段：
```bash
rm -rf build
cmake -B build -DBUILD_STAGE=0 -DASCEND_COMPUTE_UNIT=910b
cmake --build build
cmake -B build -DBUILD_STAGE=1 -DASCEND_COMPUTE_UNIT=910b
cmake --build build
```

## 参考资料

- [Ascend C算子开发文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC2/apiref/opdevg-kernel-dev/kunpengatp_ngdoc_13_0001.html)
- [CANN算子开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/80RC2/apiref/opdevg-kernel-dev.html)

