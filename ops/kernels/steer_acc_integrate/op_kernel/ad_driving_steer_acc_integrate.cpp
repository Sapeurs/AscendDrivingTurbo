/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingSteerAccIntegrate AscendC Kernel（前向-only，标量实现）。
 *
 * 数学语义与 sa_predict_npu 完全一致：沿 seg 段串行递推自行车运动学状态，
 * 每段在 [B, N] 时间轴上做一次向量化轨迹贡献。
 *
 * 关键结构（等价变换，已与 golden 对拍验证）：
 *   1) 段边界 t_list[s] = s*dT (s=0..seg-1)，t_list[seg] = seg*dT + eps(0.1)。
 *      这些区间 (t_list[s], t_list[s+1]] 恰好划分 (0, t_list[seg]]，
 *      因此每个时间点 n 只属于唯一一个段 s(n) = ceil(gt_ts/dT) - 1（裁剪到 [0, seg-1]）。
 *      于是 x_batch[n] = x_n(s(n))，无需 O(seg) 掩码累加。
 *   2) 状态递推只依赖段的 (steer, acc)，与 n 无关：每 batch 预计算段起始状态表
 *      {sx, sy, sh, sv, rau, safe_inv_acc}[s]。
 *   3) 每个输出点只需用其所属段的起始状态 + 段内 seg_ts 计算一次轨迹贡献。
 *
 * 设备侧无 libc 数学函数（见 cannbot-knowledge: kernel_no_libc_math_scalar_self_implement），
 * 故此处自带 Cody-Waite 范围约减 + Taylor 的标量 sin/cos/tan 实现。
 *
 * 精度：范围约减用 2pi 双字拆分（hi 为 8 位有效位可精确表示），
 * r = (x - n*TWO_PI_HI) - n*TWO_PI_LO，误差 ~1e-7；多项式到 x^11/x^12，
 * 在 [-pi/2, pi/2] 上绝对误差 < 1e-7。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {
// ---- 编译期常量（与 LossSteeringAccCouple.__init__ 一致）----
constexpr float SA_EPS = 1.0e-4f;   // _eps
constexpr float SA_T_LAST_EPS = 0.1f; // t_list[-1] 末尾追加的 eps
constexpr float SA_L_WHL = 3.1f;
constexpr float SA_SPD_MIN = 0.0f;
constexpr float SA_SPD_MAX = 50.0f;
constexpr float SA_DT = 0.5f;
constexpr float SA_INV_DT = 2.0f; // 1 / 0.5

constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t FLOAT_BYTES = 4;
constexpr uint32_t MIN_BUFFER_BYTES = 32;
constexpr uint32_t STATE_PLANES = 6; // sx, sy, sh, sv, rau, safe_inv_acc
constexpr uint32_t PRED_TRAJ_LAST_DIM = 2;
constexpr uint32_t INIT_STATE_LEN = 4;
constexpr uint32_t ALIGN_MASK = 31u;

// ---- 标量数学常量 ----
constexpr float TWO_PI_HI = 6.28125f;              // 2*pi 高位（8 位有效位，可精确表示）
constexpr float TWO_PI_LO = 0.001935307179586f;    // 2*pi - TWO_PI_HI
constexpr float INV_TWO_PI = 0.15915494309189535f; // 1 / (2*pi)
constexpr float PI_F = 3.14159265358979323846f;
constexpr float HALF_PI_F = 1.57079632679489661923f;

__aicore__ inline uint32_t SaAlignBytes(uint32_t bytes) {
    uint32_t aligned = (bytes + ALIGN_MASK) & ~ALIGN_MASK;
    return aligned < MIN_BUFFER_BYTES ? MIN_BUFFER_BYTES : aligned;
}

__aicore__ inline float SaAbsF(float v) { return v < 0.0f ? -v : v; }

__aicore__ inline float SaClipF(float v, float lo, float hi) {
    v = v < lo ? lo : v;
    v = v > hi ? hi : v;
    return v;
}

// 同时返回 sin(x) 与 cos(x)。x 先经 Cody-Waite 约减到 [-pi, pi]，
// 再折叠到 [-pi/2, pi/2]（cos 取符号），随后用 Taylor 多项式求值。
__aicore__ inline void SaSinCosF(float x, float &sinOut, float &cosOut) {
    float k = x * INV_TWO_PI;
    float n = (k >= 0.0f) ? static_cast<float>(static_cast<int>(k + 0.5f))
                          : static_cast<float>(static_cast<int>(k - 0.5f));
    float r = (x - n * TWO_PI_HI) - n * TWO_PI_LO;

    bool flipCos = false;
    if (r > HALF_PI_F) {
        r = PI_F - r;
        flipCos = true;
    } else if (r < -HALF_PI_F) {
        r = -PI_F - r;
        flipCos = true;
    }

    float r2 = r * r;

    // sin: r * (1 + c1 r^2 + c2 r^4 + c3 r^6 + c4 r^8 + c5 r^10)
    float sp = -1.0f / 39916800.0f; // -1/11!
    sp = sp * r2 + (1.0f / 362880.0f);
    sp = sp * r2 + (-1.0f / 5040.0f);
    sp = sp * r2 + (1.0f / 120.0f);
    sp = sp * r2 + (-1.0f / 6.0f);
    sp = sp * r2 + 1.0f;
    float sv = r * sp;

    // cos: 1 + c1 r^2 + c2 r^4 + ... + c6 r^12
    float cp = 1.0f / 479001600.0f; // 1/12!
    cp = cp * r2 + (-1.0f / 3628800.0f);
    cp = cp * r2 + (1.0f / 40320.0f);
    cp = cp * r2 + (-1.0f / 720.0f);
    cp = cp * r2 + (1.0f / 24.0f);
    cp = cp * r2 + (-1.0f / 2.0f);
    cp = cp * r2 + 1.0f;
    float cv = flipCos ? -cp : cp;

    sinOut = sv;
    cosOut = cv;
}

__aicore__ inline float SaSinF(float x) {
    float s = 0.0f;
    float c = 0.0f;
    SaSinCosF(x, s, c);
    return s;
}

__aicore__ inline float SaCosF(float x) {
    float s = 0.0f;
    float c = 0.0f;
    SaSinCosF(x, s, c);
    return c;
}

__aicore__ inline float SaTanF(float x) {
    float s = 0.0f;
    float c = 0.0f;
    SaSinCosF(x, s, c);
    return s / c;
}
} // namespace

class SteerAccIntegrateKernel {
  public:
    __aicore__ inline SteerAccIntegrateKernel() = default;

    __aicore__ inline ~SteerAccIntegrateKernel() = default;

    __aicore__ inline void Init(GM_ADDR steerAcc, GM_ADDR gtTs, GM_ADDR initState, GM_ADDR gtLoc,
        GM_ADDR predTraj, GM_ADDR vBatch, GM_ADDR tsMask, const SteerAccIntegrateTilingData &tilingData) {
        seqLen_ = tilingData.seqLen;
        seg_ = tilingData.seg;
        totalElems_ = tilingData.totalElems;
        elemsPerCore_ = tilingData.elemsPerCore;
        tailCore_ = tilingData.tailCore;
        hasGtLoc_ = (tilingData.hasGtLoc != 0u);

        steerAccGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(steerAcc));
        gtTsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gtTs));
        initStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initState));
        if (hasGtLoc_) {
            gtLocGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gtLoc));
        }
        predTrajGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(predTraj));
        vBatchGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vBatch));
        tsMaskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tsMask));

        if (seqLen_ == 0u || seg_ == 0u) {
            return;
        }

        uint32_t stateBytes = SaAlignBytes(STATE_PLANES * seg_ * FLOAT_BYTES);
        uint32_t predBytes = SaAlignBytes(PRED_TRAJ_LAST_DIM * seqLen_ * FLOAT_BYTES);
        uint32_t vBytes = SaAlignBytes(seqLen_ * FLOAT_BYTES);
        pipe_.InitBuffer(stateBuf_, stateBytes);
        pipe_.InitBuffer(predBuf_, predBytes);
        pipe_.InitBuffer(vBuf_, vBytes);
        pipe_.InitBuffer(maskBuf_, vBytes);
        stateLocal_ = stateBuf_.Get<float>();
        predLocal_ = predBuf_.Get<float>();
        vLocal_ = vBuf_.Get<float>();
        maskLocal_ = maskBuf_.Get<float>();
    }

    __aicore__ inline void Process() {
        if (totalElems_ == 0u || seqLen_ == 0u || seg_ == 0u) {
            return;
        }

        uint32_t coreIdx = GetBlockIdx();
        uint32_t start = 0u;
        uint32_t count = 0u;
        if (coreIdx < tailCore_) {
            count = elemsPerCore_ + 1u;
            start = coreIdx * (elemsPerCore_ + 1u);
        } else {
            count = elemsPerCore_;
            start = tailCore_ * (elemsPerCore_ + 1u) + (coreIdx - tailCore_) * elemsPerCore_;
        }
        if (count == 0u) {
            return;
        }

        uint32_t end = start + count;
        uint32_t firstBatch = start / seqLen_;
        uint32_t lastBatch = (end - 1u) / seqLen_;
        for (uint32_t b = firstBatch; b <= lastBatch; ++b) {
            ComputeStateTable(b);
            uint32_t nBegin = (b == firstBatch) ? (start - b * seqLen_) : 0u;
            uint32_t nEnd = (b == lastBatch) ? (end - b * seqLen_) : seqLen_;
            if (nEnd > nBegin) {
                ComputeBatchOutput(b, nBegin, nEnd);
            }
        }
    }

  private:
    // 计算 batch b 的段起始状态表：stateLocal_[plane*seg + s]。
    // plane: 0=sx,1=sy,2=sh,3=sv,4=rau,5=safe_inv_acc
    __aicore__ inline void ComputeStateTable(uint32_t b) {
        float ix = initStateGm_.GetValue(b * INIT_STATE_LEN + 0u);
        float iy = initStateGm_.GetValue(b * INIT_STATE_LEN + 1u);
        float ih = initStateGm_.GetValue(b * INIT_STATE_LEN + 2u);
        float iv = initStateGm_.GetValue(b * INIT_STATE_LEN + 3u);

        uint32_t base = b * seg_ * 2u;
        for (uint32_t s = 0u; s < seg_; ++s) {
            float aSteer = steerAccGm_.GetValue(base + s * 2u);
            float aAccl = steerAccGm_.GetValue(base + s * 2u + 1u);

            float rau = SA_EPS + SaTanF(aSteer) / SA_L_WHL;
            float absRau = SaAbsF(rau);
            float safeInvAcc = (SaAbsF(aAccl) < SA_EPS) ? 0.0f : (1.0f / (aAccl + SA_EPS));

            // 记录「进入该段之前」的状态
            stateLocal_.SetValue(0u * seg_ + s, ix);
            stateLocal_.SetValue(1u * seg_ + s, iy);
            stateLocal_.SetValue(2u * seg_ + s, ih);
            stateLocal_.SetValue(3u * seg_ + s, iv);
            stateLocal_.SetValue(4u * seg_ + s, rau);
            stateLocal_.SetValue(5u * seg_ + s, safeInvAcc);

            // 用固定步长 dT 递推到下一段
            float vTmp = iv + aAccl * SA_DT;
            float vNew = SaClipF(vTmp, SA_SPD_MIN, SA_SPD_MAX);
            float vLoss = vTmp - vNew;
            float curve = 0.5f * (vTmp + iv) * SA_DT - 0.5f * vLoss * vLoss * safeInvAcc;
            float dTheta = curve * rau;
            float sinHalf = SaSinF(0.5f * dTheta);
            float dDist = (absRau > SA_EPS) ? (2.0f / rau * sinHalf) : curve;

            float hOld = ih;
            ih = hOld + dTheta;
            ix = ix + dDist * SaCosF(0.5f * dTheta + hOld);
            iy = iy + dDist * SaSinF(0.5f * dTheta + hOld);
            iv = vNew;
        }
        // 状态表由 SetValue(S) 写入、后续由 GetValue(S) 读取，同 S 管线程序保序，无需额外同步。
    }

    // 处理 batch b 的输出点 [nBegin, nEnd)。
    __aicore__ inline void ComputeBatchOutput(uint32_t b, uint32_t nBegin, uint32_t nEnd) {
        float tLast = static_cast<float>(seg_) * SA_DT + SA_T_LAST_EPS;
        uint32_t cnt = nEnd - nBegin;
        uint32_t tsBase = b * seqLen_;

        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t n = nBegin + j;
            float t = gtTsGm_.GetValue(tsBase + n);

            // ts_mask = (gt_ts < t_list[-1]) ? 1 : 0
            float maskVal = (t < tLast) ? 1.0f : 0.0f;

            float xRes = 0.0f;
            float yRes = 0.0f;
            float vRes = 0.0f;

            // 仅当 0 < gt_ts <= t_list[-1] 时落在某个段区间内
            if (t > 0.0f && t <= tLast) {
                float q = t * SA_INV_DT;
                int32_t qi = static_cast<int32_t>(q);
                if (static_cast<float>(qi) < q) {
                    qi += 1;
                }
                int32_t si = qi - 1;
                if (si < 0) {
                    si = 0;
                }
                if (si > static_cast<int32_t>(seg_) - 1) {
                    si = static_cast<int32_t>(seg_) - 1;
                }
                uint32_t s = static_cast<uint32_t>(si);

                float baseX = stateLocal_.GetValue(0u * seg_ + s);
                float baseY = stateLocal_.GetValue(1u * seg_ + s);
                float baseH = stateLocal_.GetValue(2u * seg_ + s);
                float baseV = stateLocal_.GetValue(3u * seg_ + s);
                float rau = stateLocal_.GetValue(4u * seg_ + s);
                float safeInvAcc = stateLocal_.GetValue(5u * seg_ + s);
                float aAccl = steerAccGm_.GetValue(b * seg_ * 2u + s * 2u + 1u);

                float segTs = t - static_cast<float>(s) * SA_DT;
                float vTmp = baseV + aAccl * segTs;
                float vNew = SaClipF(vTmp, SA_SPD_MIN, SA_SPD_MAX);
                float vLoss = vTmp - vNew;
                float curve = 0.5f * (vTmp + baseV) * segTs - 0.5f * vLoss * vLoss * safeInvAcc;
                float dTheta = curve * rau;
                float absRau = SaAbsF(rau);
                float sinHalf = SaSinF(0.5f * dTheta);
                float dDist = (absRau > SA_EPS) ? (2.0f / rau * sinHalf) : curve;

                float sinArg = 0.0f;
                float cosArg = 0.0f;
                SaSinCosF(0.5f * dTheta + baseH, sinArg, cosArg);

                xRes = baseX + dDist * cosArg;
                yRes = baseY + dDist * sinArg;
                vRes = vNew;
            }

            // gt_loc 覆盖：pred_traj += gt_loc * (1 - ts_mask)
            if (hasGtLoc_) {
                float w = 1.0f - maskVal;
                uint32_t gi = (tsBase + n) * PRED_TRAJ_LAST_DIM;
                xRes += gtLocGm_.GetValue(gi) * w;
                yRes += gtLocGm_.GetValue(gi + 1u) * w;
            }

            predLocal_.SetValue(2u * j, xRes);
            predLocal_.SetValue(2u * j + 1u, yRes);
            vLocal_.SetValue(j, vRes);
            maskLocal_.SetValue(j, maskVal);
        }

        // S(SetValue) -> MTE3(DataCopyPad) 跨流水依赖：定向同步（替代 PIPE_ALL）
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        CopyOut(b, nBegin, cnt);
        // MTE3(DataCopyPad) -> S(下一 batch SetValue 覆写同 buffer) WAR 依赖：定向同步
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
    }

    __aicore__ inline void CopyOut(uint32_t b, uint32_t nBegin, uint32_t cnt) {
        if (cnt == 0u) {
            return;
        }
        uint32_t predOff = (b * seqLen_ + nBegin) * PRED_TRAJ_LAST_DIM;
        DataCopyParams predParams{1, static_cast<uint16_t>(PRED_TRAJ_LAST_DIM * cnt * FLOAT_BYTES), 0, 0};
        DataCopyPad(predTrajGm_[predOff], predLocal_, predParams);

        uint32_t scalarOff = b * seqLen_ + nBegin;
        DataCopyParams scalarParams{1, static_cast<uint16_t>(cnt * FLOAT_BYTES), 0, 0};
        DataCopyPad(vBatchGm_[scalarOff], vLocal_, scalarParams);
        DataCopyPad(tsMaskGm_[scalarOff], maskLocal_, scalarParams);
    }

  private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> stateBuf_;
    TBuf<TPosition::VECCALC> predBuf_;
    TBuf<TPosition::VECCALC> vBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;

    LocalTensor<float> stateLocal_;
    LocalTensor<float> predLocal_;
    LocalTensor<float> vLocal_;
    LocalTensor<float> maskLocal_;

    GlobalTensor<float> steerAccGm_;
    GlobalTensor<float> gtTsGm_;
    GlobalTensor<float> initStateGm_;
    GlobalTensor<float> gtLocGm_;
    GlobalTensor<float> predTrajGm_;
    GlobalTensor<float> vBatchGm_;
    GlobalTensor<float> tsMaskGm_;

    uint32_t seqLen_ = 0u;
    uint32_t seg_ = 0u;
    uint32_t totalElems_ = 0u;
    uint32_t elemsPerCore_ = 0u;
    uint32_t tailCore_ = 0u;
    bool hasGtLoc_ = false;
};

extern "C" __global__ __aicore__ void ad_driving_steer_acc_integrate(GM_ADDR steerAcc, GM_ADDR gtTs, GM_ADDR initState,
    GM_ADDR gtLoc, GM_ADDR predTraj, GM_ADDR vBatch, GM_ADDR tsMask, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(steerAccTiling, tiling);
    SteerAccIntegrateKernel kernel;
    kernel.Init(steerAcc, gtTs, initState, gtLoc, predTraj, vBatch, tsMask, steerAccTiling);
    kernel.Process();
}
