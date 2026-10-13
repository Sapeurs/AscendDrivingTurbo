/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Grouping AscendC kernel (Vector/AIV_ONLY, template<WITH_XYZ> 双实例).
 * 语义基准: Pointcept pointops 复合 grouping()（T1 operator_spec.yaml / T2 design_plan §e）。
 * - 形态 A 融合: gather + 无效 idx 置零 +（with_xyz）相对坐标（邻居−中心）+ 通道拼接（坐标前特征后）
 * - 无效 idx 判定 j<0 ∨ j>=n_total 双侧覆盖（-1 哨兵主路径 / idx<=-2 防御域 / idx>=n 越界域
 *   静默置零——R2 裁决安全超集口径，design §g）；以分支置零实现 mask 乘语义（弃 sign(idx+1) 反号缺陷）
 * - 输出行号 r = mi*nsample + (row0+k) 恰为 idx 平铺偏移 → idx 按中心连续段一次 DataCopyPad
 * - gather 按行组织: feat 行内 c 维连续（行距 cAlign 32B 对齐）; xyz/相对坐标行 12B 有效 + pad 至 32B 槽
 * - GM 数据访问一律 DataCopyPad（OD-8: GM→UB 4 参 / UB→GM 3 参），禁 GlobalTensor 标量访问;
 *   GetValue/SetValue 仅作用于 UB LocalTensor（idx 有效性扫描）
 * - V 指令 count 恒 >=8（OD-34）: Sub/Duplicate = 8 或 AlignUp(c,8)
 * - 同步（OD-23/OD-36）: 主数据流 TQue<VECIN/VECOUT,2> 双缓冲（idx/feat/xyz 入队, 相对坐标出队,
 *   bcast 中心行小队列）; idx 扫描前 / 写回前 / 释放前显式 PipeBarrier<PIPE_ALL> 兜底跨管线序
 * - 无裸 AllocTensor 循环（OD-32）: 全部经 TQue Alloc/EnQue/DeQue/Free 逐 tile 配对
 * - UB 核算（tiling 公式）: 双缓冲流式 8*R*(cAlign+cPrimeAlign) + 静态(bcast 32B 队列槽*2 + 常量)
 *   ≤ ubSize-10KB-6KB（design §a, host 侧已核算 R=0 即 GRAPH_FAILED）
 */
#include "kernel_operator.h"
using namespace AscendC;

// 兼容 CANN 8.x（仅 CompareScalar）与 CANN 9.0+（原生 Compares）
// CANN 8.x 的 cann_version.h 中 CANN_VERSION < 10^9，Compares 不存在，
// 用 CompareScalar（Level 2，5 参数签名完全一致）宏替代；
// CANN 9.0+ CANN_VERSION >= 10^9，宏不生效，直接调用原生 Compares 函数。
#if !defined(CANN_VERSION) || CANN_VERSION < 1000000000
#define Compares(dst, src, scalar, mode, count) CompareScalar(dst, src, scalar, mode, count)
#endif

namespace {
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t XYZ_UB_ROW = 8; // xyz/相对坐标行 UB 槽宽（8 float = 32B 对齐, count=8 满足 OD-34）
constexpr uint32_t XYZ_DIM = 3;    // 坐标维（相对坐标 3 通道在前）
constexpr uint32_t IDX_BYTES = sizeof(int32_t);
constexpr uint32_t TILE_ROWS_CACHE = 128; // M2: idx 单次扫描栈缓存容量（host tiling 保证 tileRows ≤ 此上限）
} // namespace

template <bool WITH_XYZ> class GroupingKernel {
  public:
    __aicore__ inline GroupingKernel() = delete;

    __aicore__ inline ~GroupingKernel() = default;

    __aicore__ inline GroupingKernel(TPipe *pipe, GM_ADDR idx, GM_ADDR feat, GM_ADDR xyz, GM_ADDR newXyz,
        GM_ADDR groupedFeat, const GroupingTilingData &tiling)
        : pipe_(pipe), blkIdx_(GetBlockIdx()) {
        mPerCore_ = tiling.mPerCore;
        mTail_ = tiling.mTail;
        mTotal_ = tiling.usedCoreNum * mPerCore_ + mTail_; // m 由分核字段精确反推（mPerCore=floor 分核不变式）
        tileRows_ = tiling.tileRows;
        nsample_ = tiling.nsample;
        c_ = tiling.c;
        nTotal_ = tiling.nTotal;
        cAlign_ = (c_ + 7) / 8 * 8;
        cPrime_ = c_ + (WITH_XYZ ? XYZ_DIM : 0);
        idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx));
        featGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(feat));
        if (WITH_XYZ) {
            xyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(xyz));
            newXyzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(newXyz));
        }
        groupedFeatGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(groupedFeat));
        InitBuffer();
    }

    __aicore__ inline void Process() {
        // 分核: 前 mTail 核多分 1 个中心（与 host 公式一致）
        uint64_t start;
        uint64_t cnt;
        if (static_cast<uint64_t>(blkIdx_) < mTail_) {
            start = static_cast<uint64_t>(blkIdx_) * (mPerCore_ + 1);
            cnt = mPerCore_ + 1;
        } else {
            start = mTail_ * (mPerCore_ + 1) + (static_cast<uint64_t>(blkIdx_) - mTail_) * mPerCore_;
            cnt = mPerCore_;
        }
        uint64_t coreEnd = start + cnt;
        if (coreEnd > mTotal_) {
            coreEnd = mTotal_; // 末核截断保护
        }
        for (uint64_t mi = start; mi < coreEnd; ++mi) {
            if (WITH_XYZ) {
                bcastUb_ = AllocBcast(mi); // 中心坐标行（Sub 第二源, 中心内全程只读）
            }
            ProcessCenter(mi);
            if (WITH_XYZ) {
                PipeBarrier<PIPE_ALL>(); // 末 tile 的 V-Sub 读 bcast 完成后方可释放槽位（OD-23）
                bcastQue_.FreeTensor(bcastUb_);
            }
        }
    }

  private:
    __aicore__ inline void InitBuffer() {
        pipe_->InitBuffer(idxQue_, DOUBLE_BUFFER, tileRows_ * IDX_BYTES);
        pipe_->InitBuffer(featQue_, DOUBLE_BUFFER, static_cast<uint64_t>(tileRows_) * cAlign_ * sizeof(float));
        if (WITH_XYZ) {
            pipe_->InitBuffer(xyzQue_, DOUBLE_BUFFER, static_cast<uint64_t>(tileRows_) * XYZ_UB_ROW * sizeof(float));
            pipe_->InitBuffer(gxyzQue_, DOUBLE_BUFFER, static_cast<uint64_t>(tileRows_) * XYZ_UB_ROW * sizeof(float));
            pipe_->InitBuffer(bcastQue_, DOUBLE_BUFFER, XYZ_UB_ROW * sizeof(float));
        }
    }

    // 中心坐标行载入（12B 有效 + pad 至 32B 槽; 队列事件承担 MTE2→V, 后续 Sub 直接读）
    __aicore__ inline LocalTensor<float> AllocBcast(uint64_t mi) {
        auto bcastUb = bcastQue_.AllocTensor<float>();
        DataCopyPad(bcastUb, newXyzGm_[mi * XYZ_DIM], {1, XYZ_DIM * sizeof(float), 0, 0, 0}, {true, 0, 0, 0});
        bcastQue_.EnQue(bcastUb);
        return bcastQue_.DeQue<float>();
    }

    __aicore__ inline void ProcessCenter(uint64_t mi) {
        uint32_t numTiles = (nsample_ + tileRows_ - 1) / tileRows_; // tile 不跨中心
        for (uint32_t t = 0; t < numTiles; ++t) {
            uint32_t row0 = t * tileRows_;
            uint32_t rows = tileRows_ < (nsample_ - row0) ? tileRows_ : (nsample_ - row0);
            ProcessTile(mi, row0, rows);
        }
    }

    __aicore__ inline void ProcessTile(uint64_t mi, uint32_t row0, uint32_t rows) {
        // ① idx tile（GM 连续段; 平铺偏移恰 = 输出行号 r = mi*nsample + row0 + k）
        auto idxUb = idxQue_.AllocTensor<int32_t>();
        DataCopyPad(idxUb, idxGm_[mi * nsample_ + row0], {1, rows * IDX_BYTES, 0, 0, 0}, {true, 0, 0, 0});
        idxQue_.EnQue(idxUb);
        idxUb = idxQue_.DeQue<int32_t>();
        PipeBarrier<PIPE_ALL>(); // MTE2→S: 标量有效性扫描前确认 idx 就绪（OD-23）

        // ② idx 单次扫描缓存（M2, T8 iter1: 基线 S 管线 70.9% bound——原实现每行 4 次 GetValue 扫描
        //    (feat gather/置零/xyz gather/Sub 各一遍), 改为单遍扫描入栈缓存, 后续循环零 GetValue 复用）
        int32_t jCache[TILE_ROWS_CACHE];
        for (uint32_t k = 0; k < rows; ++k) {
            jCache[k] = idxUb.GetValue(k);
        }

        // ③ feat gather（行内 c 维连续; 无效行不搬运, 由 ④ 分支置零; 有效性走缓存）
        auto featUb = featQue_.AllocTensor<float>();
        for (uint32_t k = 0; k < rows; ++k) {
            int32_t j = jCache[k];
            if (j >= 0 && j < static_cast<int32_t>(nTotal_)) {
                DataCopyPad(featUb[static_cast<uint64_t>(k) * cAlign_], featGm_[static_cast<uint64_t>(j) * c_],
                    {1, static_cast<uint32_t>(c_ * sizeof(float)), 0, 0, 0}, {true, 0, 0, 0});
            }
        }
        featQue_.EnQue(featUb);
        featUb = featQue_.DeQue<float>();

        // ④ 无效行 V 置零 +（with_xyz）xyz gather + 相对坐标（合并循环; 分支置零 ≡ mask 乘语义,
        //    纠正 sign(idx+1) 对 idx<=-2 反号缺陷; count=AlignUp(c,8)/8 >=8 满足 OD-34）
        LocalTensor<float> gxyzUb;
        if (WITH_XYZ) {
            auto xyzUb = xyzQue_.AllocTensor<float>();
            for (uint32_t k = 0; k < rows; ++k) {
                int32_t j = jCache[k];
                if (j >= 0 && j < static_cast<int32_t>(nTotal_)) {
                    DataCopyPad(xyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW], xyzGm_[static_cast<uint64_t>(j) * XYZ_DIM],
                        {1, XYZ_DIM * sizeof(float), 0, 0, 0}, {true, 0, 0, 0});
                }
            }
            xyzQue_.EnQue(xyzUb);
            xyzUb = xyzQue_.DeQue<float>();
            gxyzUb = gxyzQue_.AllocTensor<float>();
            for (uint32_t k = 0; k < rows; ++k) {
                int32_t j = jCache[k];
                if (j >= 0 && j < static_cast<int32_t>(nTotal_)) {
                    Sub(gxyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW], xyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW],
                        bcastUb_, XYZ_UB_ROW); // count=8>=8（OD-34）; lane3-7 无效不写出
                } else {
                    Duplicate(gxyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW], 0.0f, XYZ_UB_ROW); // 坐标段 mask 置零
                    Duplicate(featUb[static_cast<uint64_t>(k) * cAlign_], 0.0f, cAlign_);       // 特征段 mask 置零
                }
            }
            xyzQue_.FreeTensor(xyzUb);
            gxyzQue_.EnQue(gxyzUb);
            gxyzUb = gxyzQue_.DeQue<float>(); // V→MTE3 序守卫（VECOUT 队列事件）
        } else {
            for (uint32_t k = 0; k < rows; ++k) {
                int32_t j = jCache[k];
                if (j < 0 || j >= static_cast<int32_t>(nTotal_)) {
                    Duplicate(featUb[static_cast<uint64_t>(k) * cAlign_], 0.0f, cAlign_); // 无效行全零
                }
            }
        }

        PipeBarrier<PIPE_ALL>(); // V（无效行置零/相对坐标）→ MTE3 写回; 兼兜纯搬运段 MTE2→MTE3（OD-23）

        // ⑤ 写回（MTE3, 3 参 UB→GM; iter1 M1 收敛版: 2D 块化仅在 MTE3 UB 侧 stride 32B 对齐安全域启用
        //    （ Fault#2 实测: 12B/20B 字节步长数据错位）; 坐标段 UB 槽 32B stride vs 12B blockLen 无法 2D → per-row;
        //    bench 3 组 shape c=32/64/80 全命中 feat 2D 路径, MTE3 事务 feat 段 1/行→1/tile）
        uint64_t r0 = mi * nsample_ + row0;
        if (WITH_XYZ) {
            if (cAlign_ == c_) {
                // 特征段 2D: UB 侧行连续（srcStride=0）; GM 侧行间坐标 3 通道 gap → dstStride=12B
                DataCopyPad(groupedFeatGm_[r0 * cPrime_ + XYZ_DIM], featUb,
                    {static_cast<uint16_t>(rows), static_cast<uint32_t>(c_ * sizeof(float)), 0,
                        static_cast<uint32_t>((cPrime_ - c_) * sizeof(float)), 0});
            } else {
                for (uint32_t k = 0; k < rows; ++k) {
                    DataCopyPad(groupedFeatGm_[(r0 + k) * cPrime_ + XYZ_DIM],
                        featUb[static_cast<uint64_t>(k) * cAlign_],
                        {1, static_cast<uint32_t>(c_ * sizeof(float)), 0, 0, 0});
                }
            }
            for (uint32_t k = 0; k < rows; ++k) {
                DataCopyPad(groupedFeatGm_[(r0 + k) * cPrime_], gxyzUb[static_cast<uint64_t>(k) * XYZ_UB_ROW],
                    {1, XYZ_DIM * sizeof(float), 0, 0, 0});
            }
        } else {
            if (cAlign_ == c_) {
                // 输出行 UB/GM 双侧全连续 → 单条 1D 拷贝整 tile（MTE3 事务 rows→1）
                DataCopyPad(groupedFeatGm_[r0 * c_], featUb,
                    {1, static_cast<uint32_t>(rows * c_ * sizeof(float)), 0, 0, 0});
            } else {
                for (uint32_t k = 0; k < rows; ++k) {
                    DataCopyPad(groupedFeatGm_[(r0 + k) * c_], featUb[static_cast<uint64_t>(k) * cAlign_],
                        {1, static_cast<uint32_t>(c_ * sizeof(float)), 0, 0, 0});
                }
            }
        }

        PipeBarrier<PIPE_ALL>(); // MTE3 读完成后方可释放槽位（防双缓冲槽复用竞态, OD-23）
        featQue_.FreeTensor(featUb);
        if (WITH_XYZ) {
            gxyzQue_.FreeTensor(gxyzUb);
        }
        idxQue_.FreeTensor(idxUb);
    }

  private:
    TPipe *pipe_;
    uint32_t blkIdx_;
    uint64_t mTotal_;
    uint64_t mPerCore_;
    uint64_t mTail_;
    uint32_t tileRows_;
    uint32_t nsample_;
    uint32_t c_;
    uint32_t nTotal_;
    uint32_t cAlign_;
    uint32_t cPrime_;

    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<float> featGm_;
    GlobalTensor<float> xyzGm_;
    GlobalTensor<float> newXyzGm_;
    GlobalTensor<float> groupedFeatGm_;

    TQue<TPosition::VECIN, DOUBLE_BUFFER> idxQue_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER> featQue_;
    TQue<TPosition::VECIN, DOUBLE_BUFFER> xyzQue_;  // 仅 WITH_XYZ
    TQue<TPosition::VECOUT, DOUBLE_BUFFER> gxyzQue_; // 仅 WITH_XYZ: V-Sub 产 → MTE3 消
    TQue<TPosition::VECIN, DOUBLE_BUFFER> bcastQue_; // 仅 WITH_XYZ: 中心坐标行（32B 槽）
    LocalTensor<float> bcastUb_;
};

extern "C" __global__ __aicore__ void grouping(GM_ADDR idx, GM_ADDR feat, GM_ADDR xyz, GM_ADDR newXyz,
    GM_ADDR groupedFeat, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(groupingTiling, tiling);
    TPipe pipe;
    // TilingKey 分发须用 TILING_KEY_IS 宏（bev_pool_v3 先例）: ccec 依此为每个 key
    // 生成独立 kernelList 条目（_0/_1），运行时按 tilingKey 作为 funcEntry 查找；
    // 改用 tiling 数据运行时分支只产单入口，tilingKey=1 时报 BinaryGetFunctionByEntry failed。
    if (TILING_KEY_IS(0)) {
        GroupingKernel<false> kernel(&pipe, idx, feat, xyz, newXyz, groupedFeat, groupingTiling);
        kernel.Process();
    } else if (TILING_KEY_IS(1)) {
        GroupingKernel<true> kernel(&pipe, idx, feat, xyz, newXyz, groupedFeat, groupingTiling);
        kernel.Process();
    }
}
