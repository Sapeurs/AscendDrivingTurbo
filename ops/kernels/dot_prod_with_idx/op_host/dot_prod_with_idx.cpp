/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include <cstdint>

#include "dot_prod_with_idx_tiling.h"
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
// ATTR 索引置于匿名命名空间（bev_pool_v3.cpp 同款）——InferShape（namespace ops）不引用 optiling 域常量（OD-60）
constexpr size_t ATTR_N_IDX = 0;
constexpr size_t ATTR_M_IDX = 1;
constexpr size_t ATTR_H_IDX = 2;
constexpr size_t ATTR_HDIM_IDX = 3;
constexpr size_t ATTR_L_IDX = 4;
constexpr int32_t RESERVE_UB = 10 * 1024; // 10 KB（与 bev_pool_v3 先例同值）
} // namespace

namespace optiling {
template <bool is_grad> static ge::graphStatus TilingForDotProdWithIdx(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    DotProdWithIdxTilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto coreNum = platform.GetCoreNum();
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto getAttr = [attrsPtr](size_t idx) -> int64_t {
        auto ptr = attrsPtr->GetInt(idx);
        if (!ptr) {
            return 0;
        }
        return static_cast<int64_t>(*ptr);
    };
    auto n = getAttr(ATTR_N_IDX);
    auto m = getAttr(ATTR_M_IDX);
    auto h = getAttr(ATTR_H_IDX);
    auto hdim = getAttr(ATTR_HDIM_IDX);
    auto l = getAttr(ATTR_L_IDX);
    if (n <= 0 || m <= 0 || h <= 0 || hdim <= 0 || l <= 0) {
        return ge::GRAPH_FAILED; // OD-4：hdim=0 等非法入参在 host 拦截，防全零输出类故障
    }

    // 任务空间 [T10 opt3 C4] task = m 展平（v2 为 (m*3+j)*h：单任务处理单 m 全 h 头批量——标量管线开销
    // 按 3h× 摊薄 + output 原子写 3h→1 + t_j 提取稠密化）；全核均匀分配无空转核（OD-39 ①，bev_pool_v3 同款）
    auto totalTaskNum = static_cast<uint64_t>(m);
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), totalTaskNum);
    if (usedCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(usedCoreNum);
    // TilingKey 回退链（design D4）：0=主路径；2=降级档；1=全标量兜底。2/1 为运行期异常降级档，
    // host 侧无确定性异常判据 → 固定设主路径 0
    // （farthest_point_sampling.cpp:104 先例；原缺陷=未设 key 时运行期默认 tilingKey=0 而 entry _0 缺失 → 107000，T6 Fault#4）
    // TilingKey 选择：v2 边界成因 = hdim3>64 时 GatherMask 多 rep dst 落点非 32B 对齐（507035，
    // hdim=21/22 上板二分实测）→ key2 标量提取降级。[T10 opt3] t_j 提取稠密化后该约束消除，key0/key2
    // 统一为稠密主路径实现；key 公式保留仅为分发结构兼容（kernelList 三条目 + 无尾裸 else 不变）
    context->SetTilingKey((3 * hdim) > 64 ? 2 : 0);
    auto avgTaskNum = totalTaskNum / usedCoreNum;
    auto tailTaskNum = totalTaskNum % usedCoreNum;
    // 单核 m 段上界：task=m 时任务区间即 m 区间（DivCeil(·,1)+1 与 v2 公式同构，除数 1）
    auto maxMSeg = std::min<uint64_t>(static_cast<uint64_t>(m), DivCeil(avgTaskNum + 1, static_cast<uint64_t>(1)) + 1);

    // UB 预算静态校验（design c.4）：固定缓冲（按 fwd/bwd 缓冲并集上界）+ 索引缓冲 ≤ UB - 系统预留，超限分块载入
    auto alignH = CeilAlign(static_cast<uint64_t>(hdim), static_cast<uint64_t>(8));
    auto align3H = CeilAlign(static_cast<uint64_t>(3 * hdim), static_cast<uint64_t>(8));
    auto align64_3H = CeilAlign(static_cast<uint64_t>(3 * hdim), static_cast<uint64_t>(64));
    // T8 opt1（C1）：行块缓存缓冲 qBlk（h*alignH+8）；[T10 opt3] tBlk 扩 3 槽（单任务同持 r_0/r_1/r_2）
    // + 稠密化缓冲 qRep/acc/tmp/prod（各 align3H+8）+ e_j×3（各 align3H+8）+ outLocal（h+8）+ sum（8）；
    // GatherMask 掩码缓冲随稠密化移除
    uint64_t fixedElems = (h * alignH + 8) + 3 * (h * align64_3H + 8) + 7 * (align3H + 8) + (h + 8) + 8;
    uint64_t fixedBytes = fixedElems * sizeof(float) + 3 * 1024; // +3KB 事件/对齐 slack
    uint64_t idxBudget = ubSize > (RESERVE_UB + fixedBytes) ? ubSize - RESERVE_UB - fixedBytes : 1024;
    // 每 m 需 index 1 个 + rel_idx 3 个 int32（4B）
    auto idxChunkM = std::min(maxMSeg, std::max<uint64_t>(idxBudget / (4 * sizeof(int32_t)), 1));

    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_totalTaskNum(totalTaskNum);
    tiling.set_avgTaskNum(avgTaskNum);
    tiling.set_tailTaskNum(tailTaskNum);
    tiling.set_maxMSeg(maxMSeg);
    tiling.set_idxChunkM(idxChunkM);
    tiling.set_n(static_cast<uint64_t>(n));
    tiling.set_m(static_cast<uint64_t>(m));
    tiling.set_h(static_cast<uint64_t>(h));
    tiling.set_hdim(static_cast<uint64_t>(hdim));
    tiling.set_l(static_cast<uint64_t>(l));
    AD_DRIVING_LOGI("DotProdWithIdx tiling(is_grad=%d): usedCoreNum=%d, totalTaskNum=%d, avgTaskNum=%d, tailTaskNum=%d, "
                    "maxMSeg=%d, idxChunkM=%d, n=%d, m=%d, h=%d, hdim=%d, l=%d",
        static_cast<int32_t>(is_grad), static_cast<int32_t>(usedCoreNum), static_cast<int32_t>(totalTaskNum),
        static_cast<int32_t>(avgTaskNum), static_cast<int32_t>(tailTaskNum), static_cast<int32_t>(maxMSeg),
        static_cast<int32_t>(idxChunkM), static_cast<int32_t>(n), static_cast<int32_t>(m), static_cast<int32_t>(h),
        static_cast<int32_t>(hdim), static_cast<int32_t>(l));

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForDotProdWithIdx(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto getAttr = [attrs](size_t idx) -> int64_t {
        auto ptr = attrs->GetInt(idx);
        if (!ptr) {
            return ge::GRAPH_FAILED;
        }
        return static_cast<int64_t>(*ptr);
    };
    auto m = getAttr(ATTR_M_IDX);
    auto h = getAttr(ATTR_H_IDX);
    if (m <= 0 || h <= 0) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outShape = context->GetOutputShape(0);
    *outShape = {m, h}; // output (M, h)
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDotProdWithIdx(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    const auto outputDataType = context->GetRequiredInputDataType(0); // q: FLOAT
    context->SetOutputDataType(0, outputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class DotProdWithIdx : public OpDef {
  public:
    explicit DotProdWithIdx(const char *name) : OpDef(name) {
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("table")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rel_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("N").AttrType(REQUIRED).Int();
        this->Attr("M").AttrType(REQUIRED).Int();
        this->Attr("h").AttrType(REQUIRED).Int();
        this->Attr("hdim").AttrType(REQUIRED).Int();
        this->Attr("L").AttrType(REQUIRED).Int();

        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingForDotProdWithIdx<false>);
        this->AICore().AddConfig("ascend310p");
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

IMPL_OP_INFERSHAPE(DotProdWithIdx).InferShape(InferShapeForDotProdWithIdx).InferDataType(InferDataTypeForDotProdWithIdx);

OP_ADD(DotProdWithIdx);
} // namespace ops
