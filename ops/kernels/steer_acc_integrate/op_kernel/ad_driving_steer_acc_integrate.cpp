/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingSteerAccIntegrate AscendC Kernel（前向-only，向量化实现）。
 *
 * 数学语义与 sa_predict_npu 完全一致：沿 seg 段串行递推自行车运动学状态，
 * 每段在 [B, N] 时间轴上做一次轨迹贡献。
 *
 * 关键结构（等价变换，已与 golden 对拍验证）：
 *   1) 段边界 t_list[s] = s*dT (s=0..seg-1)，t_list[seg] = seg*dT + eps(0.1)。
 *      这些区间 (t_list[s], t_list[s+1]] 恰好划分 (0, t_list[seg]]，
 *      因此每个时间点 n 只属于唯一一个段 s(n) = ceil(gt_ts/dT) - 1（裁剪到 [0, seg-1]）。
 *      于是 x_batch[n] = x_n(s(n))，无需 O(seg) 掩码累加。
 *   2) 状态递推只依赖段的 (steer, acc)，与 n 无关：每 batch 预计算段起始状态表
 *      {sx, sy, sh, sv, rau, safe_inv_acc, a_accl}[s]（seg 维串行，O(seg) 标量）。
 *   3) 每个输出点只需用其所属段的起始状态 + 段内 seg_ts 计算一次轨迹贡献 → 沿 N 完全
 *      数据并行，可以整块向量化。
 *
 * 性能结构（本文件相对旧版的关键改动，见 optimization-comparison.md）：
 *   - 旧版每个时间点都用 GlobalTensor::GetValue 逐点读 GM（steer_acc / 状态 / gt_ts），
 *     并逐点做标量 sin/cos，导致 SCALAR pipe 占 86%、指令数 ~1.8 万条。
 *   - 现在 gt_ts / gt_loc 一次性 DataCopyPad 进 UB；状态表一次性算好并留在 UB；
 *     N 维按 LANE(=64, 一个 vector repeat) 分块，用 Gather 按段号取每点所需状态；
 *     sin/cos 用向量化 Cody-Waite 约减 + Taylor 多项式（与标量版同公式、同精度）；
 *     输出 x/y 通过一次 Gather 交织成 [N,2] 后一次性 DataCopyPad 写出。
 *
 * 设备侧无 libc 数学函数（见 cannbot-knowledge: kernel_no_libc_math_scalar_self_implement），
 * 故此处自带 Cody-Waite 范围约减 + Taylor 的标量/向量 sin/cos 实现。
 *
 * 精度：范围约减用 2pi 双字拆分（hi 为 8 位有效位可精确表示），
 * r = (x - n*TWO_PI_HI) - n*TWO_PI_LO，误差 ~1e-7；多项式到 x^11/x^12，
 * 在 [-pi/2, pi/2] 上绝对误差 < 1e-7。向量版与标量版逐项同系数。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {
// ---- 编译期常量（与 LossSteeringAccCouple.__init__ 一致）----
constexpr float SA_EPS = 1.0e-4f;     // _eps
constexpr float SA_T_LAST_EPS = 0.1f; // t_list[-1] 末尾追加的 eps
constexpr float SA_L_WHL = 3.1f;
constexpr float SA_SPD_MIN = 0.0f;
constexpr float SA_SPD_MAX = 50.0f;
constexpr float SA_DT = 0.5f;
constexpr float SA_INV_DT = 2.0f; // 1 / 0.5

constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t FLOAT_BYTES = 4;
constexpr float SA_FLOAT_BYTES_F = 4.0f; // float(FLOAT_BYTES)，A3 禁止 uint32->float 直接强转
constexpr uint32_t MIN_BUFFER_BYTES = 32;
// plane: 0=sx,1=sy,2=sh,3=sv,4=rau,5=safe_inv_acc,6=a_accl
constexpr uint32_t STATE_PLANES = 7;
constexpr uint32_t PRED_TRAJ_LAST_DIM = 2;
constexpr uint32_t INIT_STATE_LEN = 4;
constexpr uint32_t ALIGN_MASK = 31u;
// 一个 vector repeat 的 fp32 元素数（A2/A3: 256B / 4B = 64）
constexpr uint32_t LANE = 64u;
// 工作区 float 缓冲 lane 数（每 lane LANE 个 float）
constexpr uint32_t WORK_LANES = 34u;

// ---- 标量/向量数学常量 ----
constexpr float TWO_PI_HI = 6.28125f;              // 2*pi 高位（8 位有效位，可精确表示）
constexpr float TWO_PI_LO = 0.001935307179586f;    // 2*pi - TWO_PI_HI
constexpr float INV_TWO_PI = 0.15915494309189535f; // 1 / (2*pi)
constexpr float PI_F = 3.14159265358979323846f;
constexpr float HALF_PI_F = 1.57079632679489661923f;

// sin: r * (1 + c1 r^2 + c2 r^4 + c3 r^6 + c4 r^8 + c5 r^10)
constexpr float C_S5 = -1.0f / 39916800.0f; // -1/11!
constexpr float C_S4 = 1.0f / 362880.0f;    //  1/9!
constexpr float C_S3 = -1.0f / 5040.0f;     // -1/7!
constexpr float C_S2 = 1.0f / 120.0f;       //  1/5!
constexpr float C_S1 = -1.0f / 6.0f;        // -1/3!
constexpr float C_S0 = 1.0f;
// cos: 1 + c1 r^2 + ... + c6 r^12
constexpr float C_C6 = 1.0f / 479001600.0f;  //  1/12!
constexpr float C_C5 = -1.0f / 3628800.0f;   // -1/10!
constexpr float C_C4 = 1.0f / 40320.0f;      //  1/8!
constexpr float C_C3 = -1.0f / 720.0f;       // -1/6!
constexpr float C_C2 = 1.0f / 24.0f;         //  1/4!
constexpr float C_C1 = -1.0f / 2.0f;         // -1/2!
constexpr float C_C0 = 1.0f;

__aicore__ inline uint32_t SaAlignBytes(uint32_t bytes) {
    uint32_t aligned = (bytes + ALIGN_MASK) & ~ALIGN_MASK;
    return aligned < MIN_BUFFER_BYTES ? MIN_BUFFER_BYTES : aligned;
}

__aicore__ inline uint32_t SaAlignElems(uint32_t elems) {
    // 向上对齐到 8 个 float（32B），保证状态表每个 plane 起始 32B 对齐
    return ((elems + 7u) & ~7u);
}

__aicore__ inline float SaAbsF(float v) { return v < 0.0f ? -v : v; }

__aicore__ inline float SaClipF(float v, float lo, float hi) {
    v = v < lo ? lo : v;
    v = v > hi ? hi : v;
    return v;
}

// 同时返回 sin(x) 与 cos(x)（标量版，用于 O(seg) 状态表递推）。x 先经 Cody-Waite 约减到
// [-pi, pi]，再折叠到 [-pi/2, pi/2]（cos 取符号），随后用 Taylor 多项式求值。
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

    float sp = C_S5;
    sp = sp * r2 + C_S4;
    sp = sp * r2 + C_S3;
    sp = sp * r2 + C_S2;
    sp = sp * r2 + C_S1;
    sp = sp * r2 + C_S0;
    float sv = r * sp;

    float cp = C_C6;
    cp = cp * r2 + C_C5;
    cp = cp * r2 + C_C4;
    cp = cp * r2 + C_C3;
    cp = cp * r2 + C_C2;
    cp = cp * r2 + C_C1;
    cp = cp * r2 + C_C0;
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

        segPad_ = SaAlignElems(seg_);
        segMaxF_ = static_cast<float>(static_cast<int32_t>(seg_)) - 1.0f;
        // [A3兼容] A3 禁止 uint32->float 直接强转，须先经 int32（数值等价，seg 远小于 2^31）
        tLast_ = static_cast<float>(static_cast<int32_t>(seg_)) * SA_DT + SA_T_LAST_EPS;

        pipe_.InitBuffer(stateBuf_, STATE_PLANES * segPad_ * FLOAT_BYTES);
        pipe_.InitBuffer(tsBuf_, LANE * FLOAT_BYTES);
        pipe_.InitBuffer(workBuf_, WORK_LANES * LANE * FLOAT_BYTES);
        pipe_.InitBuffer(predCatBuf_, PRED_TRAJ_LAST_DIM * LANE * FLOAT_BYTES);
        pipe_.InitBuffer(predOutBuf_, PRED_TRAJ_LAST_DIM * LANE * FLOAT_BYTES);
        pipe_.InitBuffer(interIdxBuf_, PRED_TRAJ_LAST_DIM * LANE * sizeof(uint32_t));
        pipe_.InitBuffer(offBuf_, LANE * sizeof(uint32_t));
        pipe_.InitBuffer(intBuf_, LANE * sizeof(int32_t));
        if (hasGtLoc_) {
            pipe_.InitBuffer(gtLocBuf_, PRED_TRAJ_LAST_DIM * LANE * FLOAT_BYTES);
            pipe_.InitBuffer(gtLocIdxBuf_, PRED_TRAJ_LAST_DIM * LANE * sizeof(uint32_t));
        }

        state_ = stateBuf_.Get<float>();
        work_ = workBuf_.Get<float>();
        for (uint32_t i = 0u; i < WORK_LANES; ++i) {
            w_[i] = work_[i * LANE];
        }
        ts_ = tsBuf_.Get<float>();
        predCat_ = predCatBuf_.Get<float>();
        xRes_ = predCat_[0];
        yRes_ = predCat_[LANE];
        predOut_ = predOutBuf_.Get<float>();
        interIdx_ = interIdxBuf_.Get<uint32_t>();
        offU_ = offBuf_.Get<uint32_t>();
        offI_ = offBuf_.Get<int32_t>();
        intT_ = intBuf_.Get<int32_t>();
        // UB 不保证上电/换核后为 0：Gather 的字节偏移按 8 元素粒度读取，当 cnt 不是 8 的倍数
        // （seg=12 时 cnt=60/37/40…恒命中）时，尾段 [cnt, LANE) 会读到未初始化值。若残留垃圾被
        // 当作字节偏移，vgather 会访问 state_ 之外的 UB 地址 → aivec 异常（本仓 507035/507034 族，
        // subErrType:4）。把整段偏移表预置 0（指向 plane 首元素）可让尾段读到合法地址。
        // 注意：Cast(offI_, ...) 每次只写 [0, cnt)，不会覆盖这里预置的尾部。
        for (uint32_t k = 0u; k < LANE; ++k) {
            offU_.SetValue(k, 0u);
        }
        if (hasGtLoc_) {
            gtLoc_ = gtLocBuf_.Get<float>();
            gtLocIdx_ = gtLocIdxBuf_.Get<uint32_t>();
        }

        BuildInterleaveIndex();
        if (hasGtLoc_) {
            BuildGtLocIndex();
        }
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

        // 跨 chunk / 跨 batch 的流水同步采用「预置 flag + 每轮 wait/set」配对：
        //   V_MTE2 : 上一轮 vector 读完 ts/gt_loc，才允许下一轮 MTE2 覆写；
        //   MTE3_V : 上一轮 MTE3 搬完 pred/v/mask，才允许下一轮 vector 覆写；
        //   V_S    : 上一 batch 的 vector Gather 读完状态表，才允许下一 batch 标量重写。
        // [FIX-3] 不再预置 V_MTE2/MTE3_V 的 credit：预置 credit 在某些核/时序下会等一个被重复消费
        //   或不再到来的事件而挂死（表现为 vector core timeout、PC 每轮不同）。改为每个 chunk 内
        //   set->wait 就近配对，保证每次等待都有本轮刚发出的事件。V_S（跨 batch 状态表保护）保留。
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);

        uint32_t end = start + count;
        uint32_t firstBatch = start / seqLen_;
        uint32_t lastBatch = (end - 1u) / seqLen_;
        for (uint32_t b = firstBatch; b <= lastBatch; ++b) {
            uint32_t nBegin = (b == firstBatch) ? (start - b * seqLen_) : 0u;
            uint32_t nEnd = (b == lastBatch) ? (end - b * seqLen_) : seqLen_;
            if (nEnd <= nBegin) {
                continue;
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
            ComputeStateTable(b);
            // 状态表由 S(SetValue) 写入、随后由 V(Gather) 读取：跨流水定向同步
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID5);

            for (uint32_t n0 = nBegin; n0 < nEnd; n0 += LANE) {
                uint32_t cnt = nEnd - n0;
                if (cnt > LANE) {
                    cnt = LANE;
                }
                ComputeChunk(b, n0, cnt);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
    }

  private:
    // 交织索引：[0, LANE*4, 4, LANE*4+4, ...]，把 [x|y] 两块拼成 [x0,y0,x1,y1,...]
    __aicore__ inline void BuildInterleaveIndex() {
        for (uint32_t k = 0u; k < LANE; ++k) {
            interIdx_.SetValue(2u * k, k * FLOAT_BYTES);
            interIdx_.SetValue(2u * k + 1u, LANE * FLOAT_BYTES + k * FLOAT_BYTES);
        }
    }

    // gt_loc 去交织索引：偶地址 [0,8,16,...]（x）、奇地址 [4,12,20,...]（y）
    __aicore__ inline void BuildGtLocIndex() {
        for (uint32_t k = 0u; k < LANE; ++k) {
            gtLocIdx_.SetValue(k, 2u * k * FLOAT_BYTES);
            gtLocIdx_.SetValue(LANE + k, (2u * k + 1u) * FLOAT_BYTES);
        }
    }

    // 计算 batch b 的段起始状态表：state_[plane*segPad + s]。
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
            state_.SetValue(0u * segPad_ + s, ix);
            state_.SetValue(1u * segPad_ + s, iy);
            state_.SetValue(2u * segPad_ + s, ih);
            state_.SetValue(3u * segPad_ + s, iv);
            state_.SetValue(4u * segPad_ + s, rau);
            state_.SetValue(5u * segPad_ + s, safeInvAcc);
            state_.SetValue(6u * segPad_ + s, aAccl);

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
    }

    // 向量版 sin/cos：Cody-Waite 约减 → 折叠到 [-pi/2, pi/2] → Taylor。
    // 全部用向量指令实现，逐元素与标量版同系数，无分支（用 Cast(CEIL) + clamp 造 0/1 门）。
    template <bool NEED_COS>
    __aicore__ inline void VecSinCos(const LocalTensor<float> &sinDst, const LocalTensor<float> &cosDst,
        const LocalTensor<float> &src, int32_t cnt) {
        LocalTensor<float> r = w_[24];
        LocalTensor<float> r2 = w_[25];
        LocalTensor<float> p = w_[26];
        LocalTensor<float> q = w_[27];

        // n = rint(x / 2pi) ; r = (x - n*HI) - n*LO
        Muls(q, src, INV_TWO_PI, cnt);
        Cast(intT_, q, RoundMode::CAST_RINT, cnt);
        Cast(q, intT_, RoundMode::CAST_NONE, cnt);
        Muls(p, q, TWO_PI_HI, cnt);
        Sub(r, src, p, cnt);
        Muls(p, q, TWO_PI_LO, cnt);
        Sub(r, r, p, cnt);

        // flip = clamp(ceil(|r| - pi/2), 0, 1)
        Abs(p, r, cnt);
        Adds(p, p, -HALF_PI_F, cnt);
        Cast(q, p, RoundMode::CAST_CEIL, cnt);
        Maxs(q, q, 0.0f, cnt);
        Mins(q, q, 1.0f, cnt);
        // p = sgn(r) = 2*clamp(ceil(r),0,1) - 1
        Cast(p, r, RoundMode::CAST_CEIL, cnt);
        Maxs(p, p, 0.0f, cnt);
        Mins(p, p, 1.0f, cnt);
        Muls(p, p, 2.0f, cnt);
        Adds(p, p, -1.0f, cnt);
        Muls(p, p, PI_F, cnt);
        // rF = r + flip*(sgn*pi - 2r)
        Muls(r2, r, -2.0f, cnt);
        Add(p, p, r2, cnt);
        Mul(p, p, q, cnt);
        Add(r, r, p, cnt);

        Mul(r2, r, r, cnt);
        Muls(p, r2, C_S5, cnt);
        Adds(p, p, C_S4, cnt);
        Mul(p, p, r2, cnt);
        Adds(p, p, C_S3, cnt);
        Mul(p, p, r2, cnt);
        Adds(p, p, C_S2, cnt);
        Mul(p, p, r2, cnt);
        Adds(p, p, C_S1, cnt);
        Mul(p, p, r2, cnt);
        Adds(p, p, C_S0, cnt);
        Mul(sinDst, r, p, cnt);

        if constexpr (NEED_COS) {
            Muls(p, r2, C_C6, cnt);
            Adds(p, p, C_C5, cnt);
            Mul(p, p, r2, cnt);
            Adds(p, p, C_C4, cnt);
            Mul(p, p, r2, cnt);
            Adds(p, p, C_C3, cnt);
            Mul(p, p, r2, cnt);
            Adds(p, p, C_C2, cnt);
            Mul(p, p, r2, cnt);
            Adds(p, p, C_C1, cnt);
            Mul(p, p, r2, cnt);
            Adds(p, p, C_C0, cnt);
            // cos 符号 = 1 - 2*flip（折叠后 cos(r) = -cos(r')，与标量版 flipCos 一致）
            Muls(q, q, -2.0f, cnt);
            Adds(q, q, 1.0f, cnt);
            Mul(cosDst, p, q, cnt);
        }
    }

    // 处理 batch b 上 [n0, n0+cnt) 的输出点（cnt <= LANE）。
    __aicore__ inline void ComputeChunk(uint32_t b, uint32_t n0, uint32_t cnt) {
        const uint32_t tsBase = b * seqLen_ + n0;
        const int32_t icnt = static_cast<int32_t>(cnt);

        LocalTensor<float> ts = w_[0];
        LocalTensor<float> segTs = w_[1];
        LocalTensor<float> mask = w_[2];
        LocalTensor<float> wgt = w_[3];
        LocalTensor<float> valid = w_[4];
        LocalTensor<float> bx = w_[5];
        LocalTensor<float> by = w_[6];
        LocalTensor<float> bh = w_[7];
        LocalTensor<float> bv = w_[8];
        LocalTensor<float> rau = w_[9];
        LocalTensor<float> sia = w_[10];
        LocalTensor<float> aac = w_[11];
        LocalTensor<float> vt = w_[12];
        LocalTensor<float> vn = w_[13];
        LocalTensor<float> vl = w_[14];
        LocalTensor<float> curve = w_[15];
        LocalTensor<float> t1 = w_[16];
        LocalTensor<float> t2 = w_[17];
        LocalTensor<float> hth = w_[18];
        LocalTensor<float> arg = w_[19];
        LocalTensor<float> sh = w_[20];
        LocalTensor<float> ch = w_[21];
        LocalTensor<float> sa = w_[22];
        LocalTensor<float> ca = w_[23];
        LocalTensor<float> dd = w_[28];
        LocalTensor<float> gx = w_[29];
        LocalTensor<float> gy = w_[30];
        LocalTensor<float> segIdx = w_[31];
        LocalTensor<float> unused = w_[32];

        // ---- 1) 输入搬入 UB（WAR：等上一 chunk 的 vector 读完）----
        // [FIX-3] set->wait 就近配对：每次等待都对应本轮刚发出的事件，避免预置 credit 挂死。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

        DataCopyPadExtParams<float> padParams(false, 0, 0, 0.0f);
        DataCopyExtParams tsExt{1, static_cast<uint32_t>(cnt * FLOAT_BYTES), 0, 0, 0};
        DataCopyPad(ts, gtTsGm_[tsBase], tsExt, padParams);
        if (hasGtLoc_) {
            DataCopyExtParams locExt{1, static_cast<uint32_t>(cnt * PRED_TRAJ_LAST_DIM * FLOAT_BYTES), 0, 0, 0};
            DataCopyPad(gtLoc_, gtLocGm_[tsBase * PRED_TRAJ_LAST_DIM], locExt, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

        // ---- 2) 段号 s(n) = clamp(ceil(t/dT) - 1, 0, seg-1)，段内时间 seg_ts = t - s*dT ----
        Muls(t1, ts, SA_INV_DT, icnt);
        Cast(segIdx, t1, RoundMode::CAST_CEIL, icnt);
        Adds(segIdx, segIdx, -1.0f, icnt);
        Maxs(segIdx, segIdx, 0.0f, icnt);
        Mins(segIdx, segIdx, segMaxF_, icnt);
        Muls(t1, segIdx, SA_DT, icnt);
        Sub(segTs, ts, t1, icnt);
        // Gather 偏移（字节）：off = s * sizeof(float)
        Muls(t1, segIdx, SA_FLOAT_BYTES_F, icnt);
        Cast(offI_, t1, RoundMode::CAST_TRUNC, icnt);

        // ---- 3) 掩码 ----
        // wgt = 1 - ts_mask = 1{t > tLast}；用 floor(d)+1 使 d==0（t == tLast）落在 t >= tLast 侧
        Adds(t1, ts, -tLast_, icnt);
        Cast(wgt, t1, RoundMode::CAST_FLOOR, icnt);
        Adds(wgt, wgt, 1.0f, icnt);
        Maxs(wgt, wgt, 0.0f, icnt);
        Mins(wgt, wgt, 1.0f, icnt);
        Muls(mask, wgt, -1.0f, icnt);
        Adds(mask, mask, 1.0f, icnt);
        // valid = 1{0 < t <= tLast}
        Cast(valid, ts, RoundMode::CAST_CEIL, icnt);
        Maxs(valid, valid, 0.0f, icnt);
        Mins(valid, valid, 1.0f, icnt);
        Mul(valid, valid, mask, icnt);

        // [FIX-1] 保证 Gather 偏移表尾段恒为 0：
        //   设备侧 vgather 会按 8 元素粒度读取偏移（读取范围到 align8(cnt)），
        //   cnt 不是 8 的倍数时（如 seg=12,N=60 -> cnt=60）会读到 [cnt, align8(cnt)) 的残留值；
        //   若残留被当成字节偏移，vgather 会访问 state_ 之外的 UB 地址 ->
        //   AI Vector Core 异常（subErrType:4 / 507034）。这里在每个 chunk 显式清零尾段，
        //   不依赖 Init 的一次性预置（多 chunk / 换核 / 上层复用时可能残留脏值）。
        {
            const uint32_t cntTail = (cnt + 7u) & ~7u;   // 8 元素向上对齐，<= LANE
            if (cntTail > cnt) {
                for (uint32_t k = cnt; k < cntTail; ++k) {
                    offU_.SetValue(k, 0u);
                }
                // 标量写 UB 后，向量 Gather 前需要 S->V 同步
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID6);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID6);
            }
        }

        // ---- 4) 按段号 Gather 每点所需的状态表 plane ----
        const uint32_t planeStride = segPad_ * FLOAT_BYTES;
        Gather(bx, state_, offU_, 0u * planeStride, cnt);
        Gather(by, state_, offU_, 1u * planeStride, cnt);
        Gather(bh, state_, offU_, 2u * planeStride, cnt);
        Gather(bv, state_, offU_, 3u * planeStride, cnt);
        Gather(rau, state_, offU_, 4u * planeStride, cnt);
        Gather(sia, state_, offU_, 5u * planeStride, cnt);
        Gather(aac, state_, offU_, 6u * planeStride, cnt);

        // ---- 5) 单点轨迹贡献（逐元素，全部向量指令）----
        Mul(t1, aac, segTs, icnt);
        Add(vt, bv, t1, icnt);                      // v_tmp = v0 + a*seg_ts
        Maxs(vn, vt, SA_SPD_MIN, icnt);
        Mins(vn, vn, SA_SPD_MAX, icnt);             // v_new = clip(v_tmp)
        Sub(vl, vt, vn, icnt);                      // v_loss
        Add(t1, vt, bv, icnt);
        Muls(t1, t1, 0.5f, icnt);
        Mul(curve, t1, segTs, icnt);                // 0.5*(v_tmp + v0)*seg_ts
        Mul(t2, vl, vl, icnt);
        Mul(t2, t2, sia, icnt);
        Muls(t2, t2, 0.5f, icnt);
        Sub(curve, curve, t2, icnt);                // curve
        Mul(dd, curve, rau, icnt);                  // d_theta
        Muls(hth, dd, 0.5f, icnt);
        Add(arg, hth, bh, icnt);                    // 0.5*d_theta + h0
        VecSinCos<false>(sh, unused, hth, icnt);    // sin(0.5*d_theta)
        VecSinCos<true>(sa, ca, arg, icnt);         // sin/cos(0.5*d_theta + h0)
        // d_dist = (|rau| > eps) ? 2/rau*sin_half : curve（用 0/1 门 + 安全分母，无分支）
        Abs(t1, rau, icnt);
        Adds(t1, t1, -SA_EPS, icnt);
        Cast(t1, t1, RoundMode::CAST_CEIL, icnt);
        Maxs(t1, t1, 0.0f, icnt);
        Mins(t1, t1, 1.0f, icnt);                   // t1 = 门
        Muls(t2, t1, -1.0f, icnt);
        Adds(t2, t2, 1.0f, icnt);                   // t2 = 1 - 门
        Mul(dd, t1, rau, icnt);
        Add(dd, dd, t2, icnt);                      // 安全分母（门=0 时取 1.0）
        Muls(arg, sh, 2.0f, icnt);
        Div(arg, arg, dd, icnt);
        Mul(arg, arg, t1, icnt);
        Mul(t2, t2, curve, icnt);
        Add(dd, arg, t2, icnt);                     // d_dist
        Mul(t1, dd, ca, icnt);
        Add(xRes_, bx, t1, icnt);
        Mul(t1, dd, sa, icnt);
        Add(yRes_, by, t1, icnt);

        // ---- 6) gt_loc 覆盖：pred_traj += gt_loc * (1 - ts_mask) ----
        if (hasGtLoc_) {
            Gather(gx, gtLoc_, gtLocIdx_, 0u, cnt);
            Gather(gy, gtLoc_, gtLocIdx_[LANE], 0u, cnt);
            Mul(t1, gx, wgt, icnt);
            Add(xRes_, xRes_, t1, icnt);
            Mul(t1, gy, wgt, icnt);
            Add(yRes_, yRes_, t1, icnt);
        }

        // ---- 7) 掩掉不落在 (0, tLast] 的点，并交织成 [N,2] ----
        Mul(xRes_, xRes_, valid, icnt);
        Mul(yRes_, yRes_, valid, icnt);
        Mul(vn, vn, valid, icnt);

        // [FIX-2] 交织 Gather 的 count = cnt*PRED_TRAJ_LAST_DIM，当 cnt>32 时会 >64。
        //   保守地把单次 vgather 的元素数限制在 <=LANE(64)，拆成多次，避免超长 gather
        //   触发向量核异常/越界（subErrType:4 / 507034）。
        {
            const uint32_t total = cnt * PRED_TRAJ_LAST_DIM;
            uint32_t off = 0u;
            while (off < total) {
                uint32_t m = total - off;
                if (m > LANE) {
                    m = LANE;
                }
                Gather(predOut_[off], predCat_, interIdx_[off], 0u, m);
                off += m;
            }
        }
        // [FIX-3] chunk 末尾不再 Set V_MTE2（已在 chunk 开头 set->wait）；仅保留 V_MTE3 搬出同步。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);

        // ---- 8) 搬出（DataCopyExtParams.blockLen 单位为字节）----
        DataCopyExtParams predParams{1, static_cast<uint32_t>(PRED_TRAJ_LAST_DIM * cnt * FLOAT_BYTES), 0, 0, 0};
        DataCopyPad(predTrajGm_[(b * seqLen_ + n0) * PRED_TRAJ_LAST_DIM], predOut_, predParams);
        DataCopyExtParams scalarParams{1, static_cast<uint32_t>(cnt * FLOAT_BYTES), 0, 0, 0};
        DataCopyPad(vBatchGm_[b * seqLen_ + n0], vn, scalarParams);
        DataCopyPad(tsMaskGm_[b * seqLen_ + n0], mask, scalarParams);
    }

  private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> stateBuf_;
    TBuf<TPosition::VECCALC> tsBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> predCatBuf_;
    TBuf<TPosition::VECCALC> predOutBuf_;
    TBuf<TPosition::VECCALC> interIdxBuf_;
    TBuf<TPosition::VECCALC> offBuf_;
    TBuf<TPosition::VECCALC> intBuf_;
    TBuf<TPosition::VECCALC> gtLocBuf_;
    TBuf<TPosition::VECCALC> gtLocIdxBuf_;

    LocalTensor<float> state_;
    LocalTensor<float> work_;
    LocalTensor<float> w_[WORK_LANES];
    LocalTensor<float> ts_;
    LocalTensor<float> predCat_;
    LocalTensor<float> xRes_;
    LocalTensor<float> yRes_;
    LocalTensor<float> predOut_;
    LocalTensor<uint32_t> interIdx_;
    LocalTensor<uint32_t> offU_;
    LocalTensor<int32_t> offI_;
    LocalTensor<int32_t> intT_;
    LocalTensor<float> gtLoc_;
    LocalTensor<uint32_t> gtLocIdx_;

    GlobalTensor<float> steerAccGm_;
    GlobalTensor<float> gtTsGm_;
    GlobalTensor<float> initStateGm_;
    GlobalTensor<float> gtLocGm_;
    GlobalTensor<float> predTrajGm_;
    GlobalTensor<float> vBatchGm_;
    GlobalTensor<float> tsMaskGm_;

    uint32_t seqLen_ = 0u;
    uint32_t seg_ = 0u;
    uint32_t segPad_ = 0u;
    uint32_t totalElems_ = 0u;
    uint32_t elemsPerCore_ = 0u;
    uint32_t tailCore_ = 0u;
    bool hasGtLoc_ = false;
    float segMaxF_ = 0.0f;
    float tLast_ = 0.0f;
};

extern "C" __global__ __aicore__ void ad_driving_steer_acc_integrate(GM_ADDR steerAcc, GM_ADDR gtTs, GM_ADDR initState,
    GM_ADDR gtLoc, GM_ADDR predTraj, GM_ADDR vBatch, GM_ADDR tsMask, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(steerAccTiling, tiling);
    SteerAccIntegrateKernel kernel;
    kernel.Init(steerAcc, gtTs, initState, gtLoc, predTraj, vBatch, tsMask, steerAccTiling);
    kernel.Process();
}
