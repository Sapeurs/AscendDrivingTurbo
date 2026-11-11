/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "in_group_inds_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace std;

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    InGroupIndsTilingData tiling;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    static uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();

    if (context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr ||
        context->GetInputDesc(0) == nullptr || context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ingroupindsShape = context->GetInputShape(0)->GetStorageShape();
    auto outputShape = context->GetOutputShape(0)->GetStorageShape();
    auto dtype = context->GetInputDesc(0)->GetDataType();
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t igNum = ingroupindsShape.GetDim(0);
    uint32_t outNum = outputShape.GetDim(0);
    uint32_t dataAlign = 16;

    uint32_t usedCoreNum = std::min(coreNum, (igNum - 1) / dataAlign + 1);
    uint32_t perBlockSize = igNum / usedCoreNum;
    uint32_t loopTime = (igNum - 1) / (usedCoreNum * dataAlign) + 1;
    uint32_t tailSum = igNum - usedCoreNum * (loopTime - 1) * dataAlign;
    uint32_t tailNum = igNum - (usedCoreNum - 1) * perBlockSize;
    int32_t N = *(attrs->GetAttrPointer<int32_t>(0));
    int32_t max_group_id = *(attrs->GetAttrPointer<int32_t>(1));

    context->SetBlockDim(usedCoreNum);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_igNum(igNum);
    tiling.set_loopTime(loopTime);
    tiling.set_perBlockSize(perBlockSize);
    tiling.set_tailNum(tailNum);
    tiling.set_tailSum(tailSum);
    tiling.set_N(N);
    tiling.set_maxgroupid(max_group_id);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t syncWorkspaceSize = usedCoreNum * 32;
    size_t workspace_size = (max_group_id + 1) * 2 * usedCoreNum * sizeof(int32_t) + usedCoreNum * 32 + 1024 +
                            sysWorkspaceSize + syncWorkspaceSize;  // 需要用到的大小
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = workspace_size;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{

    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {
class InGroupInds : public OpDef {
public:
    explicit InGroupInds(const char *name) : OpDef(name)
    {
        this->Input("group_inds")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out_inds")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("N").AttrType(REQUIRED).Int();
        this->Attr("max_group_id").AttrType(REQUIRED).Int();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

OP_ADD(InGroupInds);
}  // namespace ops
