/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

namespace {
constexpr int64_t CHUNK = 64;           // 单 chunk 行数（向量列搬运 / 常驻分段粒度）
constexpr int64_t IDX_DOMAIN = 1 << 24; // idxs 值域上界（开区间），fp32 精确无损表示
constexpr int64_t IDX_I32_DOMAIN = 1LL << 31; // [T8-H1] idxI32 缓存域门（开区间）：int32 精确双射
constexpr int64_t MIN_BUF_BYTES = 32;   // TBuf 最小 32B 对齐
} // namespace

class KernelBatchedNms {
public:
    __aicore__ inline KernelBatchedNms(TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR boxes, GM_ADDR scores, GM_ADDR idxs, GM_ADDR keep,
                                GM_ADDR numOut, GM_ADDR workspace, const BatchedNmsTilingData *tiling)
    {
        N_ = tiling->N;
        nChunks_ = tiling->nChunks;
        tailRows_ = tiling->tailRows;
        thr_ = tiling->iouThreshold;
        offsetF_ = tiling->offsetF;
        mode_ = tiling->mode;
        scalarCache_ = tiling->scalarCache; // [T8-H1] host UB 预算门控档位

        boxesGm_.SetGlobalBuffer((__gm__ float *)boxes, static_cast<size_t>(N_) * 4);
        scoresGm_ = (__gm__ float *)scores; // 主流程不读 scores：输入已按 score 降序（Python/csrc 排序）
        idxsGm_.SetGlobalBuffer((__gm__ int64_t *)idxs, static_cast<size_t>(N_));
        keepGm_.SetGlobalBuffer((__gm__ int64_t *)keep, static_cast<size_t>(N_));
        numOutGm_.SetGlobalBuffer((__gm__ int64_t *)numOut, 1);

        // [T7-fix r6 ★根因修复] FetchEventID 不置 eventOccupy 位（kernel_tpipe_impl.h:499-511，
        // 恒返回各方向 ID 0）→ 与本 kernel 5 个 TQue<VECCALC,2> 队列内部 AllocEventID 抢占的
        // 同方向旗标（EnQue=MTE2_V / 回收=V_MTE2/MTE3_V，GetQueEvt 实证）计数串线：
        // V 路径（队列已分配）N≥2 必挂（×6 轮 fault PC 同型 MTE3.S 门控自旋），SCALAR 路径
        // （mode=1 提前 return 队列未分配）与 N=0 全 PASS。改 AllocEventID（占用感知，
        // 且先于队列 InitBuffer 执行）→ 显式事件取独立 ID，与队列内部事件零碰撞。
        evMte2V_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        evVMte2_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        evMte3V_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>());
        evMte2S_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>());
        evRound_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_S>()); // [T7-fix r10] evInit_ 随 Phase05 删除
        evSMte3_ = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::S_MTE3>());

        if (N_ == 0) { // 空输入：仅 num_out=0 写出
            pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));
            return;
        }

        // SCALAR 兜底公共套（mode==1 主路径，或 VECTOR 域检查失败转兜底）
        // [fix] tempBuf_ 移出公共段：原公共段 32B 与 VECTOR 段 512B 对同一 TBuf 重复
        // InitBuffer（TPipe 重复登记，mode!=1 一旦重开即 UB 越界面），改为按 mode 各自分配
        //（host SCALAR 固定预算 768B 按 temp=32B 计，两侧行为不变）。
        const int64_t suppBytes = (N_ + MIN_BUF_BYTES - 1) / MIN_BUF_BYTES * MIN_BUF_BYTES;
        pipe_->InitBuffer(suppBuf_, static_cast<uint32_t>(suppBytes));
        pipe_->InitBuffer(rowBuf_, 64);                          // 单行 4 fp32 = 16B
        pipe_->InitBuffer(numOutBuf_, static_cast<uint32_t>(MIN_BUF_BYTES));

        if (mode_ == 1) {
            pipe_->InitBuffer(tempBuf_, static_cast<uint32_t>(MIN_BUF_BYTES)); // SCALAR 单点 idx64 8B 中转（extIdx 32B 补齐读）
            pipe_->InitBuffer(keep64Buf_, 64); // [T7-fix r7] SCALAR 主模式：8B 中转段
            // [T8-H1] SCALAR UB 常驻缓存（host 预算门控，batched_nms.cpp T8-H1 同式）：
            // 消除 SCALAR 热路径每对 (i,j) 的 2×MTE2 微 DMA + 2×MTE2_S 同步对
            // （PipeUtilization 实证 aiv_mte2 78.0% / scalar_wait 84.4% 主导）。值域门控
            // idxI32：预扫单遍判域 [0,2^31)，域外自动回退 legacy per-pair DMA（语义不变）。
            // [T8-O3] 档3=idx-only（boxes 走 legacy DMA）：tier1 不可达时优先 idx 缓存——
            // idx 非降序（wrapper 组连续喂入）时 break-on-group-change 生效，组内对才走 box DMA
            if (scalarCache_ == 1 || scalarCache_ == 3) {
                pipe_->InitBuffer(scanBuf_, 512); // idx64 预扫 chunk 中转（64 行 × 8B）
            }
            if (scalarCache_ == 1 || scalarCache_ == 2) {
                pipe_->InitBuffer(boxesUBuf_, static_cast<uint32_t>(((N_ * 16) + 31) & ~31u));
            }
            if (scalarCache_ == 1 || scalarCache_ == 3) {
                pipe_->InitBuffer(idxI32Buf_, static_cast<uint32_t>(((N_ * 4) + 31) & ~31u));
            }
            return; // SCALAR 主模式：仅兜底套
        }

        // VECTOR 套（常驻数组 chunk 对齐 N_pad = nChunks*64）
        // [T7-fix r7] keep32Buf_/areasUBBuf_ 移除、keep64Buf_ 扩为 nPad*8B（keep64 全量驻 UB，
        // 供 CopyOut 单条多块 DataCopyPad 直写）——UB 预算不变（-80KB +80KB，r6b 前后均 ~179KB/192KB）。
        const int64_t nPad = nChunks_ * CHUNK;
        const uint32_t residentBytes = static_cast<uint32_t>(nPad * sizeof(float));
        pipe_->InitBuffer(codeFBuf_, residentBytes);
        pipe_->InitBuffer(suppFBuf_, residentBytes);
        pipe_->InitBuffer(keep64Buf_, static_cast<uint32_t>(nPad * sizeof(int64_t))); // keep64 全量驻留
        pipe_->InitBuffer(bcastBuf_, 6 * CHUNK * sizeof(float)); // x1/x2/y1/y2/g/a_i 广播段
        pipe_->InitBuffer(thrBuf_, CHUNK * sizeof(float));
        pipe_->InitBuffer(zerosBuf_, CHUNK * sizeof(float));
        pipe_->InitBuffer(offsetBuf_, CHUNK * sizeof(float));
        pipe_->InitBuffer(onesBuf_, CHUNK * sizeof(float));   // [A5-fix r1] Select 展开 mask 常量段
        pipe_->InitBuffer(maskU8Buf_, CHUNK);                 // [A5-fix r1] Compare 8-bit mask 中转段
        pipe_->InitBuffer(tempBuf_, 512); // Phase0 idx64 载入（rows*8B <= 512B）
        pipe_->InitBuffer(soaBuf_, 4 * CHUNK * sizeof(float));
        pipe_->InitBuffer(workBuf_, 15 * CHUNK * sizeof(float)); // [T7-fix r10] +1 段（workH2 面积内联）
        // [T7-fix r8] 列载槽（单缓冲 256B×5，替代双缓冲队列）
        pipe_->InitBuffer(x1SlotBuf_, CHUNK * sizeof(float));
        pipe_->InitBuffer(x2SlotBuf_, CHUNK * sizeof(float));
        pipe_->InitBuffer(y1SlotBuf_, CHUNK * sizeof(float));
        pipe_->InitBuffer(y2SlotBuf_, CHUNK * sizeof(float));
        pipe_->InitBuffer(aSlotBuf_, CHUNK * sizeof(float));

        codeFUbf_ = codeFBuf_.Get<float>();
        suppFUbf_ = suppFBuf_.Get<float>();
        keep64Ubf_ = keep64Buf_.Get<int64_t>(); // [T7-fix r7] keep64 全量驻留
        x1Slot_ = x1SlotBuf_.Get<float>();
        x2Slot_ = x2SlotBuf_.Get<float>();
        y1Slot_ = y1SlotBuf_.Get<float>();
        y2Slot_ = y2SlotBuf_.Get<float>();
        aSlot_ = aSlotBuf_.Get<float>();
        bcastAll_ = bcastBuf_.Get<float>();
        thrAll_ = thrBuf_.Get<float>();
        zerosAll_ = zerosBuf_.Get<float>();
        offsetAll_ = offsetBuf_.Get<float>();
        onesAll_ = onesBuf_.Get<float>();     // [A5-fix r1]
        maskU8_ = maskU8Buf_.Get<uint8_t>(); // [A5-fix r1]

        // [T7-fix r10] 轮9 偏移实测证伪：+GetLibApiWorkSpaceSize() 后 LoadChunk 的 MTE2 读越界
        // 陷阱（vector core exception）→ 入参即用户区基址（原注释正确，r9 回退）。
        // 轮10 根因终定案：毒源 = V 路径对 workspace 的任何 MTE2 读 / MTE3 写（SCALAR 与 N=0
        // 无 workspace 访问全程无恙；r8 移除 TQue 后仍挂 → 队列排除）。本轮 V 路径彻底去
        // workspace 化：列载 strided 直读 boxesGm_（Phase05 实证形）、areas 全内联，Phase05 删除。
        (void)workspace; // [T7-fix r10] V 路径 workspace 零访问（列直读输入、面积内联）

        Duplicate(zerosAll_, 0.0f, CHUNK);
        Duplicate(onesAll_, 1.0f, CHUNK); // [A5-fix r1]
        Duplicate(thrAll_, thr_, CHUNK);
        Duplicate(offsetAll_, offsetF_, CHUNK);
        Duplicate(suppFUbf_, 0.0f, nPad); // 存活掩码初值（chunk 对齐全段，Pad 行恒 0）
    }

    __aicore__ inline void Process()
    {
        if (N_ == 0) {
            WriteNumOut(0);
            return;
        }
        if (mode_ == 1) {
            ScalarProcess();
            return;
        }
        if (!Phase0()) { // 域检查失败：graceful 整批转 SCALAR 兜底（无部分提交）
            ScalarProcess();
            return;
        }
        // [T7-fix r10] Phase05 删除（workspace 去依赖）：SoA 列改 GreedyLoop 内 strided 直读
        // boxesGm_，areas 内联计算（V 同序逐位一致）。
        SetFlag<HardEvent::V_S>(evRound_); // suppF 初始化(V 写) -> 轮 0 轮首读
        GreedyLoop();
        CopyOut();
    }

private:
    // Phase0：域检查 + codeF UB 常驻直写（标量，0 <= idxs < 2^24 域内 fp32 精确无损）
    __aicore__ inline bool Phase0()
    {
        LocalTensor<int64_t> idx64Local = tempBuf_.Get<int64_t>(); // 前 512B
        for (int64_t c = 0; c < nChunks_; c++) {
            const int64_t rows = (c == nChunks_ - 1) ? tailRows_ : CHUNK;
            DataCopyExtParams ext{1, static_cast<uint32_t>(rows * sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(idx64Local, idxsGm_[c * CHUNK], ext, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
            // [R2-fix r1] 标量 GetValue 消费 MTE2 搬入：方向 MTE2_S（原 MTE2_V 为已知旧值缺陷模式）
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            for (int64_t r = 0; r < rows; r++) {
                const int64_t v = idx64Local.GetValue(r);
                if (v < 0 || v >= IDX_DOMAIN) {
                    return false; // 域外：转 SCALAR（已写 codeF 段废弃，SCALAR 路径不消费）
                }
                codeFUbf_.SetValue(c * CHUNK + r, static_cast<float>(v));
            }
            for (int64_t r = rows; r < CHUNK; r++) {
                codeFUbf_.SetValue(c * CHUNK + r, -1.0f); // Pad 行哨兵：EQ 广播比较恒 false
            }
        }
        return true;
    }

    // [T7-fix r8] TQue<VECCALC> 全部移除（毒源定案：V 路径任何位于 GreedyLoop/TQue 活动之后的
    // MTE3 store 必楔死 ×7 轮；SCALAR 无队列路径全通）。列载改 TBuf 单缓冲 + 显式 V_MTE2/MTE2_V
    // 闭合门控（Phase0/Phase05 同型，V_MTE2 保证 V 读毕才可重写、MTE2_V 保证载毕才可计算）。
    __aicore__ inline void LoadChunk(int64_t c)
    {
        // [T7-fix r10] SoA 列 strided 直读 boxesGm_（Phase05 实证形：blockCount=rows,
        // blockLen=4B, srcStride=12B），workspace MTE2 读移除。
        SetFlag<HardEvent::V_MTE2>(evVMte2_); // 上一 chunk V 读毕 -> 本轮 MTE2 可重写槽
        WaitFlag<HardEvent::V_MTE2>(evVMte2_);
        const int64_t rows = (c == nChunks_ - 1) ? tailRows_ : CHUNK;
        DataCopyExtParams extCol{static_cast<uint16_t>(rows), sizeof(float),
                                 3 * static_cast<uint32_t>(sizeof(float)), 0, 0};
        DataCopyPad(x1Slot_, boxesGm_[c * CHUNK * 4], extCol, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        DataCopyPad(x2Slot_, boxesGm_[c * CHUNK * 4 + 2], extCol, DataCopyPadExtParams<float>{false, 0, 0, 0.0f}); // [T7-fix r17]
        DataCopyPad(y1Slot_, boxesGm_[c * CHUNK * 4 + 1], extCol, DataCopyPadExtParams<float>{false, 0, 0, 0.0f}); // [T7-fix r17]
        DataCopyPad(y2Slot_, boxesGm_[c * CHUNK * 4 + 3], extCol, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
        SetFlag<HardEvent::MTE2_V>(evMte2V_); // 载毕 -> V 可计算
        WaitFlag<HardEvent::MTE2_V>(evMte2V_);
    }

    __aicore__ inline void ComputeChunk(int64_t c, LocalTensor<float> &colX1, LocalTensor<float> &colX2,
                                        LocalTensor<float> &colY1, LocalTensor<float> &colY2,
                                        LocalTensor<float> &colAreas, LocalTensor<float> &bx1,
                                        LocalTensor<float> &bx2, LocalTensor<float> &by1,
                                        LocalTensor<float> &by2, LocalTensor<float> &bg,
                                        LocalTensor<float> &ba)
    {
        LocalTensor<float> work = workBuf_.Get<float>();
        LocalTensor<float> ixMin = work;
        LocalTensor<float> ixMax = work[CHUNK];
        LocalTensor<float> iyMin = work[2 * CHUNK];
        LocalTensor<float> iyMax = work[3 * CHUNK];
        LocalTensor<float> iw = work[4 * CHUNK];
        LocalTensor<float> ih = work[5 * CHUNK];
        LocalTensor<float> inter = work[6 * CHUNK];
        LocalTensor<float> unionT = work[7 * CHUNK];
        LocalTensor<float> thrUnion = work[8 * CHUNK];
        LocalTensor<float> mIoU = work[9 * CHUNK];
        LocalTensor<float> mPos = work[10 * CHUNK];
        LocalTensor<float> mSame = work[11 * CHUNK];
        LocalTensor<float> mAlive = work[12 * CHUNK];
        LocalTensor<float> fMask = work[13 * CHUNK];
        LocalTensor<float> suppSeg = suppFUbf_[c * CHUNK];
        LocalTensor<float> codeSeg = codeFUbf_[c * CHUNK];

        // [T7-fix r10] a_j 面积内联（workspace 去依赖）：与原 Phase05 完全同序的 V 操作，
        // 逐位一致（Sub/Add/Max/Mul 链不变），写入 aSlot_（原 GM colAreas 槽复用）。
        Sub(aSlot_, colX2, colX1, CHUNK);
        Add(aSlot_, aSlot_, offsetAll_, CHUNK);
        Max(aSlot_, aSlot_, zerosAll_, CHUNK);
        LocalTensor<float> workH2 = work[14 * CHUNK]; // [T7-fix r10] 第 15 段（面积高）
        Sub(workH2, colY2, colY1, CHUNK);
        Add(workH2, workH2, offsetAll_, CHUNK);
        Max(workH2, workH2, zerosAll_, CHUNK);
        Mul(aSlot_, aSlot_, workH2, CHUNK);
        Max(ixMin, bx1, colX1, CHUNK);
        Min(ixMax, bx2, colX2, CHUNK);
        Max(iyMin, by1, colY1, CHUNK);
        Min(iyMax, by2, colY2, CHUNK);
        Sub(iw, ixMax, ixMin, CHUNK);
        Add(iw, iw, offsetAll_, CHUNK);
        Max(iw, iw, zerosAll_, CHUNK);
        Sub(ih, iyMax, iyMin, CHUNK);
        Add(ih, ih, offsetAll_, CHUNK);
        Max(ih, ih, zerosAll_, CHUNK);
        Mul(inter, iw, ih, CHUNK);
        Add(unionT, ba, aSlot_, CHUNK); // union = a_i + a_j
        Sub(unionT, unionT, inter, CHUNK);
        Mul(thrUnion, thrAll_, unionT, CHUNK);
        // [A5-fix r1] Compare mask 输出统一 8-bit：CANN 9.1.0 下 dav_3510 VcmpvImpl
        // static_assert（SupportType<U, uint8_t, int8_t>）、910B CheckVcmpvDtype、910_93
        // psts 字节打包写入均按 byte-mask 语义实现，float mask 属非法用法（A5 编译 assert
        // 暴露，910B release 下为静默写坏）。Compare 写 u8 0/1 byte-mask 后经 Select 展开为
        // float 0/1（true=1.0f / false=0.0f，与原 float mask 逐位一致），下游 Mul/Add 不变。
        Compare(maskU8_, inter, thrUnion, CMPMODE::GT, CHUNK);     // inter > thr * union
        Select<float, uint8_t>(mIoU, maskU8_, onesAll_, zerosAll_, SELMODE::VSEL_TENSOR_TENSOR_MODE, CHUNK);
        Compare(maskU8_, unionT, zerosAll_, CMPMODE::GT, CHUNK);    // union > 0（退化框不抑制）
        Select<float, uint8_t>(mPos, maskU8_, onesAll_, zerosAll_, SELMODE::VSEL_TENSOR_TENSOR_MODE, CHUNK);
        Compare(maskU8_, codeSeg, bg, CMPMODE::EQ, CHUNK);         // 同批（codeF EQ 广播）
        Select<float, uint8_t>(mSame, maskU8_, onesAll_, zerosAll_, SELMODE::VSEL_TENSOR_TENSOR_MODE, CHUNK);
        Compare(maskU8_, suppSeg, zerosAll_, CMPMODE::EQ, CHUNK); // 存活（未被抑制）
        Select<float, uint8_t>(mAlive, maskU8_, onesAll_, zerosAll_, SELMODE::VSEL_TENSOR_TENSOR_MODE, CHUNK);
        Mul(fMask, mIoU, mPos, CHUNK);
        Mul(fMask, fMask, mSame, CHUNK);
        Mul(fMask, fMask, mAlive, CHUNK);
        Add(suppSeg, suppSeg, fMask, CHUNK); // in-place 抑制累加（f=1 => alive => 原值 0，恒 0/1）
    }

    __aicore__ inline void GreedyLoop()
    {
        LocalTensor<float> rowLocal = rowBuf_.Get<float>();
        LocalTensor<float> bx1 = bcastAll_;
        LocalTensor<float> bx2 = bcastAll_[CHUNK];
        LocalTensor<float> by1 = bcastAll_[2 * CHUNK];
        LocalTensor<float> by2 = bcastAll_[3 * CHUNK];
        LocalTensor<float> bg = bcastAll_[4 * CHUNK];
        LocalTensor<float> ba = bcastAll_[5 * CHUNK];
        int64_t keepCnt = 0; // [T7-fix r10] evInit_ 随 Phase05 删除（areas 无 V 依赖）
        for (int64_t i = 0; i < N_; i++) {
            WaitFlag<HardEvent::V_S>(evRound_); // 等上一轮 Add(V 写 suppF) / 初始 Duplicate 完成
            if (suppFUbf_.GetValue(i) > 0.5f) {
                SetFlag<HardEvent::V_S>(evRound_); // 轮空补 Set 维持严格配对
                continue;
            }
            keep64Ubf_.SetValue(keepCnt, static_cast<int64_t>(i)); // [T7-fix r7] keep 直接写 int64 全量驻留段
            keepCnt++;
            DataCopyExtParams extRow{1, 4 * sizeof(float), 0, 0, 0};
            DataCopyPad(rowLocal, boxesGm_[i * 4], extRow, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            // [R2-fix r1] 标量 GetValue 消费：方向 MTE2_S
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
            const float x1i = rowLocal.GetValue(0);
            const float x2i = rowLocal.GetValue(1);
            const float y1i = rowLocal.GetValue(2);
            const float y2i = rowLocal.GetValue(3);
            const float gi = codeFUbf_.GetValue(i); // S 区标量读（Phase0 标量写）
            // [T7-fix r10] a_i 内联标量计算（workspace 去依赖）：公式与 Phase05 V 链同序
            // （w=Max(x2-x1+off,0), h=Max(y2-y1+off,0), a=w*h），fp32 标量运算逐位一致。
            float awI = x2i - x1i + offsetF_;
            awI = awI > 0.0f ? awI : 0.0f;
            float ahI = y2i - y1i + offsetF_;
            ahI = ahI > 0.0f ? ahI : 0.0f;
            const float ai = awI * ahI;
            Duplicate(bx1, x1i, CHUNK);
            Duplicate(bx2, x2i, CHUNK);
            Duplicate(by1, y1i, CHUNK);
            Duplicate(by2, y2i, CHUNK);
            Duplicate(bg, gi, CHUNK);
            Duplicate(ba, ai, CHUNK);
            const int64_t startChunk = (i + 1) / CHUNK;
            // [T7-fix r8] 预载合并入单缓冲 LoadChunk（每 chunk 自带 V_MTE2/MTE2_V 门控）
            for (int64_t c = startChunk; c < nChunks_; c++) {
                LoadChunk(c); // [T7-fix r8] 单缓冲显式门控载（TQue 移除，牺牲 MTE2/V 重叠换正确性）
                ComputeChunk(c, x1Slot_, x2Slot_, y1Slot_, y2Slot_, aSlot_, bx1, bx2, by1, by2, bg, ba);
            }
            SetFlag<HardEvent::V_S>(evRound_); // 本轮 Add 完成 -> 下一轮轮首读
        }
        // [R2-fix r1] 纪律 1：消费最后一轮 Set（Set: Init 1 + 轮 N；Wait: 轮首 N + 此处 1，配对平衡）
        WaitFlag<HardEvent::V_S>(evRound_);
        keepCnt_ = keepCnt;
    }

    __aicore__ inline void CopyOut()
    {
        // [T7-fix r7] 单条多块 DataCopyPad 直写（blockCount=keepCnt, blockLen=8B, strides=0 →
        // keepCnt*8B 连续），消灭 copy 动态循环：ccec 对「DataCopyPad(MTE3) 动态 trip 循环」的
        // modulo-scheduling 将迭代 k-1 的 MTE3.S 完成门控提升到稳态循环头且不剥离首轮 copy
        // （轮 0-6 fault PC 同型自旋：0x2ef4/0x2c00/0x2974/0x2b54/0x19f0/0x2a74）；SCALAR 体因
        // conditional+内层循环结构逃过该调度。单条 DMA 无循环即无调度面；8B*keepCnt
        // 天然只写有效字节（T6 候选 B 尾段越界消解）。
        if (keepCnt_ > 0) {
            LocalTensor<int64_t> keep64All = keep64Buf_.Get<int64_t>();
            SetFlag<HardEvent::S_MTE3>(evSMte3_); // GreedyLoop S 写 keep64 完成 -> MTE3 可读
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyExtParams extAll{static_cast<uint16_t>(keepCnt_), static_cast<uint32_t>(sizeof(int64_t)),
                                     0, 0, 0};
            DataCopyPad(keepGm_[0], keep64All, extAll);
            SetFlag<HardEvent::MTE3_V>(evMte3V_); // 单条 DMA 完成闭合对（直线段）
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        WriteNumOut(keepCnt_);
    }

    __aicore__ inline void WriteNumOut(int64_t keepCnt)
    {
        LocalTensor<int64_t> numOutLocal = numOutBuf_.Get<int64_t>();
        numOutLocal.SetValue(0, keepCnt);
        PipeBarrier<PIPE_ALL>(); // [T7-fix r2] S 写 -> MTE3（直线段，N=0/N=1 实证可用形）
        DataCopyExtParams ext{1, sizeof(int64_t), 0, 0, 0};
        DataCopyPad(numOutGm_, numOutLocal, ext);
    }

    // SCALAR 兜底：suppB 全程 UB（GM 零直读直写）；两轮标量扫描（N>10240 或域检查失败触发）
    __aicore__ inline void ScalarProcess()
    {
        // [T7-diag r16c] 诊断 stash（临时，诊断后移除）：首对 (i=0,j=1) 的坐标/idx/inter/union
        // 写入 keep 槽 0-3 直读。slot1={x1i,x2i} slot2={y1i,y2i} slot3={idxI,idxJ}
        // （diag 读回后另有 4 槽后写：{inter,unionT,idxI2,idxJ2+supp}）
        float diagX1 = 0.0f, diagX2 = 0.0f, diagY1 = 0.0f, diagY2 = 0.0f;
        int64_t diagIdxI = -77, diagIdxJ = -77;
        float diagInter = -77.0f, diagUnion = -77.0f;
        LocalTensor<uint8_t> suppBUbf = suppBuf_.Get<uint8_t>();
        LocalTensor<float> rowLocal = rowBuf_.Get<float>();
        LocalTensor<int64_t> idx64Local = tempBuf_.Get<int64_t>();
        LocalTensor<int64_t> keep64Local = keep64Buf_.Get<int64_t>();
        const int64_t n = N_;
        for (int64_t i = 0; i < n; i++) { // 标量清零（uint8 向量清零 API 未确证，兜底路径从稳）
            suppBUbf.SetValue(i, static_cast<uint8_t>(0));
        }
        // [T8-O3] 缓存装载按档位拆分：boxes 常驻（档1/2）、idx 常驻（档1/3，预扫含非降序探测）
        LocalTensor<float> boxesUbf;
        LocalTensor<int32_t> idxI32Ubf;
        bool boxesCached = false;
        bool idxCached = false;
        if (scalarCache_ == 1 || scalarCache_ == 2) {
            boxesUbf = boxesUBuf_.Get<float>();
            for (int64_t c = 0; c < nChunks_; c++) {
                const int64_t rows = (c == nChunks_ - 1) ? tailRows_ : CHUNK;
                uint32_t bytes = static_cast<uint32_t>(rows * 4 * sizeof(float));
                if (bytes < MIN_BUF_BYTES) {
                    bytes = MIN_BUF_BYTES; // [T7-fix r13] sub-32B MTE2 stale 教训（尾 dummy 不消费）
                }
                DataCopyExtParams extB{1, bytes, 0, 0, 0};
                DataCopyPad(boxesUbf[c * CHUNK * 4], boxesGm_[c * CHUNK * 4], extB,
                            DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            }
            boxesCached = true;
        }
        if (scalarCache_ == 1 || scalarCache_ == 3) {
            idxI32Ubf = idxI32Buf_.Get<int32_t>();
            LocalTensor<int64_t> scan64Local = scanBuf_.Get<int64_t>();
            idxCached = true;
            // [T8-O2] 预扫顺带探测 idx 非降序（零额外读）：非降序成立（wrapper 组连续排序）
            // 时内层循环可 break-on-group-change；域门失败路径照旧，标志不消费
            int64_t prevIdx = -1; // 域门 [0,2^31) 保证首值 ≥ 0 > -1
            for (int64_t c = 0; c < nChunks_ && idxCached; c++) {
                const int64_t rows = (c == nChunks_ - 1) ? tailRows_ : CHUNK;
                uint32_t bytes = static_cast<uint32_t>(rows * sizeof(int64_t));
                if (bytes < MIN_BUF_BYTES) {
                    bytes = MIN_BUF_BYTES; // 同上（尾 dummy 不消费）
                }
                DataCopyExtParams extI{1, bytes, 0, 0, 0};
                DataCopyPad(scan64Local, idxsGm_[c * CHUNK], extI,
                            DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                // [R2-fix r1] 标量 GetValue 消费：方向 MTE2_S（邻接配对，Phase0 同型）
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                for (int64_t r = 0; r < rows; r++) {
                    const int64_t v = scan64Local.GetValue(r);
                    if (v < 0 || v >= IDX_I32_DOMAIN) {
                        idxCached = false; // 域外：idx 回退 legacy per-pair DMA（部分填充段不消费）
                        break;
                    }
                    if (v < prevIdx) {
                        idxNonDec_ = false;
                    } else {
                        prevIdx = v;
                    }
                    idxI32Ubf.SetValue(c * CHUNK + r, static_cast<int32_t>(v));
                }
            }
        }
        if (scalarCache_ >= 1) {
            // boxes 全量 MTE2 完成收尾同步（idx 预扫同步仅覆盖其前序，此对兜底全队列 drain）
            SetFlag<HardEvent::MTE2_S>(evMte2S_);
            WaitFlag<HardEvent::MTE2_S>(evMte2S_);
        }
        // [T7-fix r13 ★] sub-32B DMA 定案（OD-82①/OD-42/OD-73 教训命中）：MTE2 载入 blockLen<32B
        // 交付陈旧数据（行 16B/idx 8B 载入全 stale → 抑制全失效，全量对拍 5 FAIL 实证）；
        // MTE3 存 blockLen∈[16,256)B 楔死（轮 0-7）。全部载入补齐 32B 对齐块（dummy 尾，
        // 语义区外数据不可信即不消费）。
        DataCopyExtParams extRow{1, 2 * 4 * static_cast<uint32_t>(sizeof(float)), 0, 0, 0}; // 32B（16B 有效+16B dummy）
        DataCopyExtParams extIdx{1, 4 * static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};   // 32B（8B 有效+24B dummy）
        DataCopyExtParams extKeep1{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};     // MTE3 8B 实证可用
        int64_t keepCnt = 0;
        for (int64_t i = 0; i < n; i++) { // round1：贪心抑制（输入已按 score 降序）
            if (suppBUbf.GetValue(i) != 0) {
                continue;
            }
            // [T7-fix r4→r12] 访问时即定保留（贪心不变量：潜在抑制者 j<i 均已处理）→ keep 8B 直写
            // 内联至本轮循环体（round2 删除）。r12：移除 r4b 注入的 Duplicate V 空转——其与
            // MTE2 行载竞态清零框坐标（抑制全失效，全量对拍 5 FAIL 定案），纯 S 循环已由
            // 域外 smoke 实证可完成（copy 均落 GM），V 空转防挂对象（V 路径）已退场。
            keep64Local.SetValue(0, static_cast<int64_t>(i));
            SetFlag<HardEvent::S_MTE3>(evSMte3_);
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            DataCopyPad(keepGm_[keepCnt], keep64Local, extKeep1);
            SetFlag<HardEvent::MTE3_V>(evMte3V_);
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
            keepCnt++;
            // [T8-H1] i 侧行/idx 读取：缓存命中走 UB GetValue（零 MTE2/零同步），未命中走 legacy
            float x1i, y1i, x2i, y2i;
            if (boxesCached) {
                x1i = boxesUbf.GetValue(i * 4 + 0);
                y1i = boxesUbf.GetValue(i * 4 + 1);
                x2i = boxesUbf.GetValue(i * 4 + 2);
                y2i = boxesUbf.GetValue(i * 4 + 3);
            } else {
                DataCopyPad(rowLocal, boxesGm_[i * 4], extRow, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                // [R2-fix r1] 标量 GetValue 消费：方向 MTE2_S
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                // [T7-fix r17 ★精度根因] (N,4) 行布局为 [x1,y1,x2,y2]（golden 同款）：原生成码按
                // [x1,x2,y1,y2] 解读（x2↔y1 列交换）→ x2-x1=0 → inter=0 → 抑制全失效。
                x1i = rowLocal.GetValue(0);
                y1i = rowLocal.GetValue(1);
                x2i = rowLocal.GetValue(2);
                y2i = rowLocal.GetValue(3);
            }
            int64_t idxI;
            if (idxCached) {
                idxI = static_cast<int64_t>(idxI32Ubf.GetValue(i));
            } else {
                DataCopyPad(idx64Local, idxsGm_[i], extIdx, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                // [R2-fix r1] 标量 GetValue 消费：方向 MTE2_S
                SetFlag<HardEvent::MTE2_S>(evMte2S_);
                WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                idxI = idx64Local.GetValue(0);
            }
            if (i == 0) {
                diagX1 = x1i; diagX2 = x2i; diagY1 = y1i; diagY2 = y2i; diagIdxI = idxI;
            }
            float iwI = x2i - x1i + offsetF_;
            iwI = iwI > 0.0f ? iwI : 0.0f;
            float ihI = y2i - y1i + offsetF_;
            ihI = ihI > 0.0f ? ihI : 0.0f;
            const float ai = iwI * ihI;
            for (int64_t j = i + 1; j < n; j++) {
                if (suppBUbf.GetValue(j) != 0) {
                    continue;
                }
                // [T8-O1] idx 前置：跨组判定只依赖 idx（与 box 值独立），先读 idx 即跳——
                // 画像 ~99.9% 对为跨组，缓存路径省 4 次 box UB 读/对；判定序与抑制序不变 → 位级一致
                int64_t idxJ;
                if (idxCached) {
                    idxJ = static_cast<int64_t>(idxI32Ubf.GetValue(j));
                } else {
                    DataCopyPad(idx64Local, idxsGm_[j], extIdx, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                    // [R2-fix r1] 标量 GetValue 消费：方向 MTE2_S
                    SetFlag<HardEvent::MTE2_S>(evMte2S_);
                    WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                    idxJ = idx64Local.GetValue(0);
                }
                if (idxJ != idxI) {
                    // [T8-O2] 输入 idx 非降序成立（wrapper 组连续排序喂入）时组间 idx 严格递增 →
                    // 直接 break 省全部后续跨组对扫描（组内 j 升序扫描序与抑制序不变 → 位级一致）；
                    // 非降序未证实（legacy/随机序输入）维持 continue 原行为
                    if (idxCached && idxNonDec_) {
                        break;
                    }
                    continue; // 跨批不抑制
                }
                // [T8-H1] j 侧行读取（仅组内对到达）：缓存命中走 UB GetValue，未命中走 legacy
                float x1j, y1j, x2j, y2j;
                if (boxesCached) {
                    x1j = boxesUbf.GetValue(j * 4 + 0);
                    y1j = boxesUbf.GetValue(j * 4 + 1);
                    x2j = boxesUbf.GetValue(j * 4 + 2);
                    y2j = boxesUbf.GetValue(j * 4 + 3);
                } else {
                    DataCopyPad(rowLocal, boxesGm_[j * 4], extRow, DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                    // [R2-fix r1] 标量 GetValue 消费：方向 MTE2_S
                    SetFlag<HardEvent::MTE2_S>(evMte2S_);
                    WaitFlag<HardEvent::MTE2_S>(evMte2S_);
                    // [T7-fix r17] 同款列映射修正（j 侧）
                    x1j = rowLocal.GetValue(0);
                    y1j = rowLocal.GetValue(1);
                    x2j = rowLocal.GetValue(2);
                    y2j = rowLocal.GetValue(3);
                }
                float ixMin = x1i > x1j ? x1i : x1j;
                float ixMax = x2i < x2j ? x2i : x2j;
                float iyMin = y1i > y1j ? y1i : y1j;
                float iyMax = y2i < y2j ? y2i : y2j;
                float iw = ixMax - ixMin + offsetF_;
                iw = iw > 0.0f ? iw : 0.0f;
                float ih = iyMax - iyMin + offsetF_;
                ih = ih > 0.0f ? ih : 0.0f;
                const float inter = iw * ih;
                float iwJ = x2j - x1j + offsetF_;
                iwJ = iwJ > 0.0f ? iwJ : 0.0f;
                float ihJ = y2j - y1j + offsetF_;
                ihJ = ihJ > 0.0f ? ihJ : 0.0f;
                const float unionT = ai + iwJ * ihJ - inter;
                if (i == 0 && j == i + 1) {
                    diagInter = inter; diagUnion = unionT; diagIdxJ = idxJ; // [T8-H1] idx64Local 缓存态不再刷新
                }
                if (unionT > 0.0f && inter > thr_ * unionT) {
                    suppBUbf.SetValue(j, static_cast<uint8_t>(1));
                }
            }
        }
        // [P1 契约恢复] keep[M..N) 填 -1：csrc keep 张量全长 N 且 at::zeros 预置 0，尾部残留 0
        // 会被 `keep >= 0` 掩码误判为有效索引 0。恢复旧契约尾部语义后，Python 侧恢复无同步
        // 掩码提取（order[keep[keep >= 0]]，不再 .item() 强制同步）。keep64Buf_ 64B = 8 × int64
        // 作 -1 常量段整块 DMA 写出（块间内容不变无需逐块同步，尾块按剩余字节数收窄；
        // 64B 落在实证可用面 8B~256B 内）。
        const int64_t tail = n - keepCnt;
        if (tail > 0) {
            constexpr int64_t NEG_CHUNK = 8;
            for (int64_t q = 0; q < NEG_CHUNK; q++) {
                keep64Local.SetValue(q, static_cast<int64_t>(-1));
            }
            SetFlag<HardEvent::S_MTE3>(evSMte3_); // 标量写 -1 常量段毕 -> MTE3 可读
            WaitFlag<HardEvent::S_MTE3>(evSMte3_);
            int64_t off = 0;
            for (; off + NEG_CHUNK <= tail; off += NEG_CHUNK) {
                DataCopyPad(keepGm_[keepCnt + off], keep64Local,
                    DataCopyExtParams{1, static_cast<uint32_t>(NEG_CHUNK * sizeof(int64_t)), 0, 0, 0});
            }
            if (off < tail) {
                DataCopyPad(keepGm_[keepCnt + off], keep64Local,
                    DataCopyExtParams{1, static_cast<uint32_t>((tail - off) * sizeof(int64_t)), 0, 0, 0});
            }
            SetFlag<HardEvent::MTE3_V>(evMte3V_); // 尾部填充落盘闭合对
            WaitFlag<HardEvent::MTE3_V>(evMte3V_);
        }
        // [T7-fix r4] round2 已删除：keep 在 round1 访问时直写（贪心不变量），仅剩 num_out。
        WriteNumOut(keepCnt);
    }

private:
    TPipe *pipe_ = nullptr;
    int64_t N_ = 0;
    int64_t nChunks_ = 0;
    int64_t tailRows_ = 0;
    float thr_ = 0.0f;
    float offsetF_ = 0.0f;
    uint32_t mode_ = 0;
    uint32_t scalarCache_ = 0; // [T8-H1] 0=legacy / 1=boxes+idxI32 / 2=boxes-only
    bool idxNonDec_ = true;    // [T8-O2] idx 非降序探测（预扫顺带，域门失败/乱序输入置 false）
    int64_t keepCnt_ = 0;

    GlobalTensor<float> boxesGm_;
    __gm__ float *scoresGm_ = nullptr;
    GlobalTensor<int64_t> idxsGm_;
    GlobalTensor<int64_t> keepGm_;
    GlobalTensor<int64_t> numOutGm_;

    TBuf<TPosition::VECCALC> suppBuf_;
    TBuf<TPosition::VECCALC> codeFBuf_;
    TBuf<TPosition::VECCALC> suppFBuf_;
    TBuf<TPosition::VECCALC> bcastBuf_;
    TBuf<TPosition::VECCALC> thrBuf_;
    TBuf<TPosition::VECCALC> zerosBuf_;
    TBuf<TPosition::VECCALC> offsetBuf_;
    TBuf<TPosition::VECCALC> onesBuf_;   // [A5-fix r1] float 1.0 常量段
    TBuf<TPosition::VECCALC> maskU8Buf_; // [A5-fix r1] 8-bit mask 中转段
    TBuf<TPosition::VECCALC> rowBuf_;
    TBuf<TPosition::VECCALC> tempBuf_;
    TBuf<TPosition::VECCALC> soaBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> keep64Buf_;
    TBuf<TPosition::VECCALC> numOutBuf_;
    // [T8-H1] SCALAR UB 常驻缓存（host 预算门控 scalarCache_>=1 才分配）
    TBuf<TPosition::VECCALC> boxesUBuf_;
    TBuf<TPosition::VECCALC> idxI32Buf_;
    TBuf<TPosition::VECCALC> scanBuf_; // idx64 预扫 chunk 中转
    // [T7-fix r8] 列载槽（TBuf 单缓冲，替代 5×TQue<VECCALC,2>）
    TBuf<TPosition::VECCALC> x1SlotBuf_;
    TBuf<TPosition::VECCALC> x2SlotBuf_;
    TBuf<TPosition::VECCALC> y1SlotBuf_;
    TBuf<TPosition::VECCALC> y2SlotBuf_;
    TBuf<TPosition::VECCALC> aSlotBuf_;

    LocalTensor<float> codeFUbf_;
    LocalTensor<int64_t> keep64Ubf_; // [T7-fix r7]
    LocalTensor<float> suppFUbf_;
    LocalTensor<float> x1Slot_;
    LocalTensor<float> x2Slot_;
    LocalTensor<float> y1Slot_;
    LocalTensor<float> y2Slot_;
    LocalTensor<float> aSlot_;
    LocalTensor<float> bcastAll_;
    LocalTensor<float> thrAll_;
    LocalTensor<float> zerosAll_;
    LocalTensor<float> offsetAll_;
    LocalTensor<float> onesAll_;      // [A5-fix r1]
    LocalTensor<uint8_t> maskU8_;    // [A5-fix r1] Compare 8-bit mask 中转

    event_t evMte2V_ = static_cast<event_t>(0);
    event_t evVMte2_ = static_cast<event_t>(0);
    event_t evMte3V_ = static_cast<event_t>(0); // [R2-fix r1]
    event_t evMte2S_ = static_cast<event_t>(0); // [R2-fix r1]
    event_t evRound_ = static_cast<event_t>(0);
    event_t evSMte3_ = static_cast<event_t>(0); // [T7-fix r3] S_MTE3 邻接预门控（Phase0 同型）
};

extern "C" __global__ __aicore__ void batched_nms(GM_ADDR boxes, GM_ADDR scores, GM_ADDR idxs,
                                                  GM_ADDR keep, GM_ADDR num_out, GM_ADDR workspace,
                                                  GM_ADDR tiling)
{
    if (GetBlockIdx() != 0) {
        return; // 单核退化式（V1：coreUsed=1，其余核直接空转返回）
    }
    GET_TILING_DATA(tilingData, tiling);
#if __CCE_AICORE__ == 310
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    TPipe pipe;
    KernelBatchedNms op(&pipe);
    op.Init(boxes, scores, idxs, keep, num_out, workspace, &tilingData);
    op.Process();
}
