/**
 * @file SolveTriangular_tiling.cpp
 * @brief SolveTriangular算子的Host端Tiling实现
 * @description 包含Tiling计算、形状推导、数据类型推导和算子注册
 */
#include "ge/utils.h"
#include "solve_triangular_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdio>
#include <algorithm>

namespace optiling {

constexpr uint32_t BLOCK_SIZE = 32;  // 32字节对齐
constexpr uint32_t BUFFER_NUM = 2;   // 双缓冲

/**
 * @brief 计算32字节对齐所需的元素数
 * @param elemBytes 每个元素的字节数
 * @return 对齐所需的元素数
 */
static inline uint32_t GetAlignElements(uint32_t elemBytes)
{
    return BLOCK_SIZE / elemBytes;
}

/**
 * @brief Tiling计算函数
 * @param context 算子上下文
 * @return 执行状态
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto inputATensor = context->GetInputTensor(0);  // 三角矩阵A
    auto inputBTensor = context->GetInputTensor(1);  // 矩阵B

    if (inputATensor == nullptr || inputBTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取数据类型
    ge::DataType dtype = inputATensor->GetDataType();
    uint32_t elemBytes = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    uint32_t dataType = (dtype == ge::DT_FLOAT16) ? 1 : 0;

    // 获取形状信息
    auto shapeA = inputATensor->GetShapeSize();
    auto shapeB = inputBTensor->GetShapeSize();
    auto storageShapeA = inputATensor->GetStorageShape();
    auto storageShapeB = inputBTensor->GetStorageShape();

    uint32_t dimNumA = storageShapeA.GetDimNum();
    uint32_t dimNumB = storageShapeB.GetDimNum();

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取upper属性
    const bool *upperPtr = attrs->GetAttrPointer<bool>(0);
    bool isUpper = (upperPtr != nullptr) ? *upperPtr : true;

    // 获取unitriangular属性
    const bool *unitriPtr = attrs->GetAttrPointer<bool>(1);
    bool isUnitriangular = (unitriPtr != nullptr) ? *unitriPtr : false;

    uint32_t batchSize = 1;
    uint32_t matrixN = 0;
    uint32_t matrixK = 0;

    // A: (*, n, n), B: (*, n, k) 或 B: (*, k, n) 取决于left
    if (dimNumA >= 2) {
        matrixN = static_cast<uint32_t>(storageShapeA.GetDim(dimNumA - 1));

        // 计算batch维度
        for (uint32_t i = 0; i < dimNumA - 2; ++i) {
            batchSize *= static_cast<uint32_t>(storageShapeA.GetDim(i));
        }
    }

    if (dimNumB >= 2) {
        // AX = B, B: (*, n, k)
        matrixK = static_cast<uint32_t>(storageShapeB.GetDim(dimNumB - 1));
    } else if (dimNumB == 1) {
        // B是向量，k=1
        matrixK = 1;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNum();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    uint32_t alignElems = GetAlignElements(elemBytes);
    uint32_t alignedN = AlignUp(matrixN, alignElems);
    uint32_t alignedK = AlignUp(matrixK, alignElems);

    // 按batch维度切分到不同核（均衡切分）
    uint32_t usedCoreNum = std::min(coreNum, batchSize);
    uint32_t batchPerCore = batchSize / usedCoreNum;
    uint32_t batchRemainder = batchSize % usedCoreNum;

    // 根据UB大小计算单次循环可处理多少个batch
    // UB空间分配:
    //   inQueueB: singleLoopTask * alignedK * elemBytes
    //   outQueueX: singleLoopTask * alignedK * elemBytes
    //   aRowQueue: singleLoopTask * alignedN * elemBytes
    //   预留16KB作为系统开销
    uint32_t alignedKBufferSize = alignedK * elemBytes;
    uint32_t alignedNBufferSize = alignedN * elemBytes;
    uint32_t perBatchBytes = (alignedKBufferSize * 2 + alignedNBufferSize) * BUFFER_NUM;  // 每个batch所需UB空间

    // 去掉预留的16KB, 以及处理对角线的tmpLocal所需的buffer
    uint32_t availableUB = static_cast<uint32_t>(ubSize) - 16 * 1024 - alignedKBufferSize * BUFFER_NUM;

    uint32_t maxBatchByUB = availableUB / perBatchBytes;
    // 前batchRemainder个核处理(batchPerCore+1)个，后面的核处理batchPerCore个
    uint32_t maxBatchThisCore = batchPerCore + (batchRemainder > 0 ? 1 : 0);
    uint32_t singleLoopTask = std::min(maxBatchByUB, maxBatchThisCore);
    singleLoopTask = std::max(singleLoopTask, 1u);  // 至少1个

    SolveTriangularTilingData tilingData;

    tilingData.set_batchSize(batchSize);
    tilingData.set_matrixN(matrixN);
    tilingData.set_matrixK(matrixK);

    tilingData.set_isUpper(isUpper ? 1 : 0);
    tilingData.set_isUnitriangular(isUnitriangular ? 1 : 0);

    tilingData.set_coreNum(usedCoreNum);
    tilingData.set_batchPerCore(batchPerCore);
    tilingData.set_batchRemainder(batchRemainder);
    tilingData.set_singleLoopTask(singleLoopTask);

    tilingData.set_alignedN(alignedN);
    tilingData.set_alignedK(alignedK);

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    context->SetBlockDim(usedCoreNum);

    // tilingKey 仅按数据类型区分: 0=float, 1=fp16
    context->SetTilingKey(dataType);

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * @brief 形状推导函数
 * @param op 算子对象
 * @return 执行状态
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    // 获取输入形状
    const gert::Shape *shapeA = context->GetInputShape(0);
    const gert::Shape *shapeB = context->GetInputShape(1);
    gert::Shape *outputShape = context->GetOutputShape(0);

    if (shapeA == nullptr || shapeB == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输出形状与B相同
    // 对于AX=B，X: (*, n, k)
    // 对于XA=B，X: (*, k, n)
    *outputShape = *shapeB;

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导函数
 * @param op 算子对象
 * @return 执行状态
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // 获取输入数据类型
    ge::DataType inputType = context->GetInputDataType(0);

    // 输出类型与输入相同
    context->SetOutputDataType(0, inputType);

    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * @brief SolveTriangular算子定义类
 * @description 求解三角线性方程组 AX=B 或 XA=B
 */
class SolveTriangular : public OpDef {
public:
    explicit SolveTriangular(const char *name) : OpDef(name)
    {
        // 三角矩阵A: (*, n, n)
        this->Input("A")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // 矩阵B: (*, n, k) 或 (*, k, n)
        this->Input("B")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // 解矩阵X: 与B形状相同
        this->Output("X")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // upper: A是否为上三角矩阵
        this->Attr("upper").AttrType(REQUIRED).Bool();

        // unitriangular: A的对角线是否假定为1
        this->Attr("unitriangular").AttrType(OPTIONAL).Bool(false);  // 默认False

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);

        // 支持的硬件平台
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

// 注册算子
OP_ADD(SolveTriangular);

}  // namespace ops