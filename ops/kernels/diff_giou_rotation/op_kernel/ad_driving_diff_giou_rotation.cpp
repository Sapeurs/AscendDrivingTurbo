/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * DiffGiouRotation kernel (scalar geometry + vector sin/cos).
 *
 * 每个 pair（一对旋转框）的执行流:
 *   角点 -> 16 路线段求交 -> 角点包含 -> 24 候选顶点 -> 质心归一化极角排序 -> 鞋带面积 -> GIoU
 * 语义与 mmcv.ops.diff_iou_rotated + rotate_iou_loss.py::diff_giou_rotation 等价，
 * 公式与常量细节见 docs/01_需求分析.md §3 / docs/02_方案设计.md §4。
 *
 * arch35 约束（知识库依据见 docs/01_需求分析.md §11）:
 *   - 不使用 V->V 链；sin/cos 由 vector 计算后仅被标量读取。
 *   - 跨流水交接统一走 SyncEvent<HardEvent>（FetchEventID + SetFlag/WaitFlag），
 *     方向为 MTE2_S / S_V / V_S / S_MTE3；不使用全局屏障。
 *   - 不使用 __simd_vf__、不使用 Xor/And/ShiftRight/Compare 标量重载。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {
// 同 pipe 内 Set 后立即 Wait；eventId 由 TPipe 统一分配（与仓内 addrelu/relu 一致）
template <HardEvent event>
__aicore__ inline void SyncEvent() {
    auto eventId = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

constexpr uint32_t BOX_DIM = 7;
constexpr uint32_t CORNER_NUM = 4;
constexpr uint32_t INTER_NUM = 16;
constexpr uint32_t MAX_VERTICES = 24;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t ALIGN_MASK = 31U;
constexpr float INTER_EPSILON = 1e-8f;   // mmcv EPSILON: 求交坐标的数值稳定项
constexpr float INBOX_EPSILON = 1e-6f;   // 角点包含容差
constexpr float HALF = 0.5f;

__aicore__ inline uint32_t AlignUp32(uint32_t x) {
    return (x + ALIGN_MASK) & ~ALIGN_MASK;
}

__aicore__ inline float AbsF(float x) {
    return x < 0.0f ? -x : x;
}

// 极角序比较（等价 argsort(atan2(y, x))，无需超越函数）：
// 上半平面（含 +x 轴）在前；同半平面内夹角 < pi，叉积符号即角度符号。
__aicore__ inline bool AngleLess(const float *nx, const float *ny, int a, int b) {
    const bool aUpper = (ny[a] > 0.0f) || (ny[a] == 0.0f && nx[a] >= 0.0f);
    const bool bUpper = (ny[b] > 0.0f) || (ny[b] == 0.0f && nx[b] >= 0.0f);
    if (aUpper != bUpper) {
        return aUpper;
    }
    return (nx[a] * ny[b] - ny[a] * nx[b]) > 0.0f;
}
} // namespace

class DiffGiouRotationKernel {
  public:
    __aicore__ inline DiffGiouRotationKernel() = default;

    __aicore__ inline ~DiffGiouRotationKernel() = default;

    __aicore__ inline void Init(GM_ADDR pred, GM_ADDR target, GM_ADDR giou,
        const DiffGiouRotationTilingData &tilingData) {
        // TilingData 字段为 lowerCamel 且不带下划线（NAMING.md §3）；下划线只用于 Kernel 成员
        coreDataNum_ = tilingData.coreDataNum;
        coreDataNumLast_ = tilingData.coreDataNumLast;
        tilePairs_ = tilingData.tilePairs;
        mode_ = tilingData.mode;
        gtSwapXy_ = tilingData.gtSwapXy;
        eps_ = tilingData.eps;
        if (tilePairs_ == 0) {
            tilePairs_ = 1;
        }

        const uint32_t blockIdx = GetBlockIdx();
        uint32_t offsetPairs = 0;
        uint32_t taskNum = 0;
        if (blockIdx < coreDataNumLast_) {
            taskNum = coreDataNum_ + 1;
            offsetPairs = blockIdx * (coreDataNum_ + 1);
        } else {
            taskNum = coreDataNum_;
            offsetPairs = coreDataNumLast_ * (coreDataNum_ + 1) +
                          (blockIdx - coreDataNumLast_) * coreDataNum_;
        }
        pairNum_ = taskNum;

        const int64_t baseOffset = static_cast<int64_t>(offsetPairs);
        predGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(pred) + baseOffset * BOX_DIM,
            static_cast<int64_t>(pairNum_) * BOX_DIM);
        targetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(target) + baseOffset * BOX_DIM,
            static_cast<int64_t>(pairNum_) * BOX_DIM);
        giouGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(giou) + baseOffset,
            static_cast<int64_t>(pairNum_));

        const uint32_t boxBytes = AlignUp32(tilePairs_ * BOX_DIM * sizeof(float));
        const uint32_t outBytes = AlignUp32(tilePairs_ * sizeof(float));
        const uint32_t scalarBytes = AlignUp32(2 * tilePairs_ * sizeof(float));
        pipe_.InitBuffer(inPredQ_, BUFFER_NUM, boxBytes);
        pipe_.InitBuffer(inTargetQ_, BUFFER_NUM, boxBytes);
        pipe_.InitBuffer(outQ_, BUFFER_NUM, outBytes);
        pipe_.InitBuffer(alphaBuf_, scalarBytes);
        pipe_.InitBuffer(sinBuf_, scalarBytes);
        pipe_.InitBuffer(cosBuf_, scalarBytes);

    }

    __aicore__ inline void Process() {
        if (pairNum_ == 0) {
            return;
        }
        const uint32_t loopCount = (pairNum_ + tilePairs_ - 1) / tilePairs_;
        for (uint32_t i = 0; i < loopCount; ++i) {
            const uint32_t start = i * tilePairs_;
            const uint32_t cur = (pairNum_ - start < tilePairs_) ? (pairNum_ - start) : tilePairs_;
            CopyIn(start, cur);
            Compute(cur);
            CopyOut(start, cur);
        }
    }

  private:
    __aicore__ inline void CopyIn(uint32_t start, uint32_t cur) {
        DataCopyParams copyParams{1, static_cast<uint16_t>(cur * BOX_DIM * sizeof(float)), 0, 0};
        DataCopyPadParams padParams{false, 0, 0, 0};

        LocalTensor<float> predLocal = inPredQ_.AllocTensor<float>();
        DataCopyPad(predLocal, predGm_[start * BOX_DIM], copyParams, padParams);
        inPredQ_.EnQue(predLocal);

        LocalTensor<float> targetLocal = inTargetQ_.AllocTensor<float>();
        DataCopyPad(targetLocal, targetGm_[start * BOX_DIM], copyParams, padParams);
        inTargetQ_.EnQue(targetLocal);
    }

    __aicore__ inline void Compute(uint32_t cur) {
        LocalTensor<float> predLocal = inPredQ_.template DeQue<float>();
        LocalTensor<float> targetLocal = inTargetQ_.template DeQue<float>();
        // 本 kernel 的消费端是标量（GetValue），DeQue 自带的 MTE2->V 不能覆盖 MTE2->S
        SyncEvent<HardEvent::MTE2_S>();
        LocalTensor<float> outLocal = outQ_.template AllocTensor<float>();
        LocalTensor<float> alphaLocal = alphaBuf_.Get<float>();
        LocalTensor<float> sinLocal = sinBuf_.Get<float>();
        LocalTensor<float> cosLocal = cosBuf_.Get<float>();

        // 1) 标量抽取 alpha（pred 在前 cur 个，target 在后 cur 个）
        for (uint32_t i = 0; i < cur; ++i) {
            alphaLocal.SetValue(i, predLocal.GetValue(i * BOX_DIM + 6));
            alphaLocal.SetValue(cur + i, targetLocal.GetValue(i * BOX_DIM + 6));
        }
        // S -> V：标量写 alpha 完成后才能被 vector Sin/Cos 读取
        SyncEvent<HardEvent::S_V>();

        // 2) vector sin/cos（2*cur 个角）
        Sin(sinLocal, alphaLocal, 2 * cur);
        Cos(cosLocal, alphaLocal, 2 * cur);
        // 3) V -> S 交接必须显式完成，否则标量可能读到陈旧值
        SyncEvent<HardEvent::V_S>();

        // 4) 逐 pair 几何
        for (uint32_t i = 0; i < cur; ++i) {
            outLocal.SetValue(i, ComputePair(predLocal, targetLocal, sinLocal, cosLocal, cur, i));
        }
        // S -> MTE3：标量写 outLocal 完成后才能被 DataCopyPad 搬出
        SyncEvent<HardEvent::S_MTE3>();

        outQ_.EnQue(outLocal);
        inPredQ_.FreeTensor(predLocal);
        inTargetQ_.FreeTensor(targetLocal);
    }

    __aicore__ inline void CopyOut(uint32_t start, uint32_t cur) {
        LocalTensor<float> outLocal = outQ_.template DeQue<float>();
        DataCopyParams copyParams{1, static_cast<uint16_t>(cur * sizeof(float)), 0, 0};
        DataCopyPad(giouGm_[start], outLocal, copyParams);
        outQ_.FreeTensor(outLocal);
    }

    // 角点包含判定：以 bx 的 a=bx[0], b=bx[1], d=bx[3] 构造局部正交基，容差 ±1e-6
    __aicore__ inline void InBox(const float *qx, const float *qy, const float *bx, const float *by,
        bool *out) const {
        const float ax = bx[0];
        const float ay = by[0];
        const float abx = bx[1] - ax;
        const float aby = by[1] - ay;
        const float adx = bx[3] - ax;
        const float ady = by[3] - ay;
        const float normAb = abx * abx + aby * aby;
        const float normAd = adx * adx + ady * ady;
        for (int m = 0; m < static_cast<int>(CORNER_NUM); ++m) {
            const float amx = qx[m] - ax;
            const float amy = qy[m] - ay;
            // 退化（基向量为零）时 mmcv 得到 nan -> 比较为 false；这里用大值实现同一语义
            const float r1 = (normAb > 0.0f) ? ((abx * amx + aby * amy) / normAb) : 1e30f;
            const float r2 = (normAd > 0.0f) ? ((adx * amx + ady * amy) / normAd) : 1e30f;
            out[m] = (r1 > -INBOX_EPSILON) && (r1 < 1.0f + INBOX_EPSILON) &&
                     (r2 > -INBOX_EPSILON) && (r2 < 1.0f + INBOX_EPSILON);
        }
    }

    __aicore__ inline float ComputePair(const LocalTensor<float> &predLocal,
        const LocalTensor<float> &targetLocal, const LocalTensor<float> &sinLocal,
        const LocalTensor<float> &cosLocal, uint32_t alphaCount, uint32_t i) const {
        const uint32_t pb = i * BOX_DIM;
        const float px = predLocal.GetValue(pb + 0);
        const float py = predLocal.GetValue(pb + 1);
        const float pz = predLocal.GetValue(pb + 2);
        const float pl = predLocal.GetValue(pb + 3);
        const float pw = predLocal.GetValue(pb + 4);
        const float ph = predLocal.GetValue(pb + 5);

        const uint32_t tb = i * BOX_DIM;
        const float t0 = targetLocal.GetValue(tb + 0);
        const float t1 = targetLocal.GetValue(tb + 1);
        const float tz = targetLocal.GetValue(tb + 2);
        const float tl = targetLocal.GetValue(tb + 3);
        const float tw = targetLocal.GetValue(tb + 4);
        const float th = targetLocal.GetValue(tb + 5);

        // target 布局为 (y, x, z, l, w, h, yaw)：gt_swap_xy=1 时 x<-t1, y<-t0
        const float gx = (gtSwapXy_ != 0) ? t1 : t0;
        const float gy = (gtSwapXy_ != 0) ? t0 : t1;

        const float sp = sinLocal.GetValue(i);
        const float cp = cosLocal.GetValue(i);
        const float st = sinLocal.GetValue(alphaCount + i);
        const float ct = cosLocal.GetValue(alphaCount + i);

        // ---- 角点（等价 bmm 旋转）----
        float c1x[CORNER_NUM];
        float c1y[CORNER_NUM];
        float c2x[CORNER_NUM];
        float c2y[CORNER_NUM];
        const float unitX[CORNER_NUM] = {HALF, -HALF, -HALF, HALF};
        const float unitY[CORNER_NUM] = {HALF, HALF, -HALF, -HALF};
        for (int k = 0; k < static_cast<int>(CORNER_NUM); ++k) {
            const float lx1 = unitX[k] * pl;
            const float ly1 = unitY[k] * pw;
            c1x[k] = px + lx1 * cp - ly1 * sp;
            c1y[k] = py + lx1 * sp + ly1 * cp;
            const float lx2 = unitX[k] * tl;
            const float ly2 = unitY[k] * tw;
            c2x[k] = gx + lx2 * ct - ly2 * st;
            c2y[k] = gy + lx2 * st + ly2 * ct;
        }

        // ---- 16 路线段求交（严格不等式掩码 + (num + eps_) 坐标）----
        float ix[INTER_NUM];
        float iy[INTER_NUM];
        bool imask[INTER_NUM];
        for (int e1 = 0; e1 < static_cast<int>(CORNER_NUM); ++e1) {
            const int e1n = (e1 + 1) & 3;
            const float x1 = c1x[e1];
            const float y1 = c1y[e1];
            const float x2 = c1x[e1n];
            const float y2 = c1y[e1n];
            for (int e2 = 0; e2 < static_cast<int>(CORNER_NUM); ++e2) {
                const int e2n = (e2 + 1) & 3;
                const float x3 = c2x[e2];
                const float y3 = c2y[e2];
                const float x4 = c2x[e2n];
                const float y4 = c2y[e2n];
                const int idx = e1 * static_cast<int>(CORNER_NUM) + e2;

                const float num = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
                ix[idx] = 0.0f;
                iy[idx] = 0.0f;
                if (num == 0.0f) {
                    // 共线（或平行）边不产生交点
                    imask[idx] = false;
                    continue;
                }
                const float denT = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4);
                const float denU = (x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3);
                const float tpar = denT / num;
                const float upar = -denU / num;
                const bool valid = (tpar > 0.0f) && (tpar < 1.0f) && (upar > 0.0f) && (upar < 1.0f);
                imask[idx] = valid;
                if (valid) {
                    const float te = denT / (num + INTER_EPSILON);
                    ix[idx] = x1 + te * (x2 - x1);
                    iy[idx] = y1 + te * (y2 - y1);
                }
            }
        }

        // ---- 角点包含 ----
        bool c1InC2[CORNER_NUM];
        bool c2InC1[CORNER_NUM];
        InBox(c1x, c1y, c2x, c2y, c1InC2);
        InBox(c2x, c2y, c1x, c1y, c2InC1);

        // ---- 有效顶点集（最多 24 个）----
        float vx[MAX_VERTICES];
        float vy[MAX_VERTICES];
        int cnt = 0;
        for (int k = 0; k < static_cast<int>(CORNER_NUM); ++k) {
            if (c1InC2[k]) {
                vx[cnt] = c1x[k];
                vy[cnt] = c1y[k];
                ++cnt;
            }
        }
        for (int k = 0; k < static_cast<int>(CORNER_NUM); ++k) {
            if (c2InC1[k]) {
                vx[cnt] = c2x[k];
                vy[cnt] = c2y[k];
                ++cnt;
            }
        }
        for (int k = 0; k < static_cast<int>(INTER_NUM); ++k) {
            if (imask[k]) {
                vx[cnt] = ix[k];
                vy[cnt] = iy[k];
                ++cnt;
            }
        }

        // ---- 交集面积（质心归一化 + 极角插入排序 + 鞋带公式）----
        float inter = 0.0f;
        if (cnt >= 3) {
            float sx = 0.0f;
            float sy = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                sx += vx[k];
                sy += vy[k];
            }
            const float invCnt = 1.0f / static_cast<float>(cnt);
            const float mx = sx * invCnt;
            const float my = sy * invCnt;
            float nx[MAX_VERTICES];
            float ny[MAX_VERTICES];
            int ord[MAX_VERTICES];
            for (int k = 0; k < cnt; ++k) {
                nx[k] = vx[k] - mx;
                ny[k] = vy[k] - my;
                ord[k] = k;
            }
            for (int a = 1; a < cnt; ++a) {
                const int key = ord[a];
                int b = a - 1;
                while (b >= 0 && AngleLess(nx, ny, key, ord[b])) {
                    ord[b + 1] = ord[b];
                    --b;
                }
                ord[b + 1] = key;
            }
            float total = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                const int k2 = (k + 1 == cnt) ? 0 : (k + 1);
                const int ia = ord[k];
                const int ib = ord[k2];
                total += vx[ia] * vy[ib] - vy[ia] * vx[ib];
            }
            inter = AbsF(total) * HALF;
        }

        // ---- 外接范围（只取两框 8 个角点，与源码一致）----
        float maxx = c1x[0];
        float minx = c1x[0];
        float maxy = c1y[0];
        float miny = c1y[0];
        for (int k = 1; k < static_cast<int>(CORNER_NUM); ++k) {
            maxx = (c1x[k] > maxx) ? c1x[k] : maxx;
            minx = (c1x[k] < minx) ? c1x[k] : minx;
            maxy = (c1y[k] > maxy) ? c1y[k] : maxy;
            miny = (c1y[k] < miny) ? c1y[k] : miny;
        }
        for (int k = 0; k < static_cast<int>(CORNER_NUM); ++k) {
            maxx = (c2x[k] > maxx) ? c2x[k] : maxx;
            minx = (c2x[k] < minx) ? c2x[k] : minx;
            maxy = (c2y[k] > maxy) ? c2y[k] : maxy;
            miny = (c2y[k] < miny) ? c2y[k] : miny;
        }

        // ---- GIoU ----
        float unionVal = 0.0f;
        float iou = 0.0f;
        float closure = 0.0f;
        if (mode_ == 0) {
            const float zmax1 = pz + AbsF(ph) * HALF;
            const float zmin1 = pz - AbsF(ph) * HALF;
            const float zmax2 = tz + AbsF(th) * HALF;
            const float zmin2 = tz - AbsF(th) * HALF;
            const float top = (zmax1 < zmax2) ? zmax1 : zmax2;
            const float bot = (zmin1 > zmin2) ? zmin1 : zmin2;
            float zOverlap = top - bot;
            if (zOverlap < 0.0f) {
                zOverlap = 0.0f;
            }
            const float inter3d = inter * zOverlap;
            unionVal = AbsF(pl * pw * ph) + AbsF(tl * tw * th) - inter3d + eps_;
            iou = inter3d / unionVal;
            const float zSpan = ((zmax1 > zmax2) ? zmax1 : zmax2) - ((zmin1 < zmin2) ? zmin1 : zmin2);
            closure = (maxx - minx) * (maxy - miny) * zSpan + eps_;
        } else {
            unionVal = AbsF(pl * pw) + AbsF(tl * tw) - inter + eps_;
            iou = inter / unionVal;
            closure = (maxx - minx) * (maxy - miny) + eps_;
        }
        return iou - (closure - unionVal) / closure;
    }

  private:
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inPredQ_;
    TQue<TPosition::VECIN, BUFFER_NUM> inTargetQ_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQ_;
    TBuf<TPosition::VECCALC> alphaBuf_;
    TBuf<TPosition::VECCALC> sinBuf_;
    TBuf<TPosition::VECCALC> cosBuf_;

    GlobalTensor<float> predGm_;
    GlobalTensor<float> targetGm_;
    GlobalTensor<float> giouGm_;

    uint32_t coreDataNum_ = 0;
    uint32_t coreDataNumLast_ = 0;
    uint32_t tilePairs_ = 1;
    uint32_t pairNum_ = 0;
    uint32_t mode_ = 0;
    uint32_t gtSwapXy_ = 1;
    float eps_ = 1e-6f;
};

extern "C" __global__ __aicore__ void ad_driving_diff_giou_rotation(GM_ADDR pred, GM_ADDR target, GM_ADDR giou,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    DiffGiouRotationKernel kernel;
    kernel.Init(pred, target, giou, tilingData);
    kernel.Process();
}
