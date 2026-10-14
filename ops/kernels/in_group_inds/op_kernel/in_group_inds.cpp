/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

namespace {
constexpr int32_t DEFAULT_SYNCALL_NEED_SIZE = 8;
constexpr int32_t QUEUE_SIZE = 1;
}  // namespace

class InGroupIndsKernel {
public:
    __aicore__ inline InGroupIndsKernel()
    {}

    __aicore__ inline void Init(__gm__ uint8_t *groupGm, __gm__ uint8_t *outGm, __gm__ uint8_t *workGm,
                                uint32_t usedCoreNum, uint32_t igNum, uint32_t loopTime, uint32_t tailNum,
                                uint32_t tailSum, uint32_t perBlockSize, int32_t maxgroupid)
    {
        this->usedCoreNum = usedCoreNum;
        this->igNum = igNum;
        this->loopTime = loopTime;
        this->tailNum = tailNum;
        this->tailSum = tailSum;
        this->maxgroupid = maxgroupid;
        this->perBlockSize = perBlockSize;
        this->blockIdx = GetBlockIdx();

        uint32_t realNum = (blockIdx == usedCoreNum - 1) ? tailNum : perBlockSize;
        uint32_t maxBlockSize = (perBlockSize > tailNum) ? perBlockSize : tailNum;

        groupGlobal.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t *>(groupGm + blockIdx * perBlockSize * sizeof(int64_t)), realNum);
        outGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(outGm + blockIdx * perBlockSize * sizeof(int64_t)),
                                  realNum);

        size_t cntOffset = 0;
        size_t prefixOffset = (maxgroupid + 1) * usedCoreNum * sizeof(int32_t);
        gcounter.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workGm + cntOffset),
                                 (maxgroupid + 1) * usedCoreNum);
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workGm + prefixOffset),
                               (maxgroupid + 1) * usedCoreNum);

        pipe.InitBuffer(inQueueGroup, QUEUE_SIZE, maxBlockSize * sizeof(int64_t));
        pipe.InitBuffer(outQueueInds, QUEUE_SIZE, maxBlockSize * sizeof(int64_t));
        pipe.InitBuffer(countQueue, QUEUE_SIZE, (maxgroupid + 1) * sizeof(int32_t));
        pipe.InitBuffer(prefixQueue, QUEUE_SIZE, (maxgroupid + 1) * sizeof(int32_t));
        pipe.InitBuffer(offsetQueue, QUEUE_SIZE, (maxgroupid + 1) * sizeof(int32_t));
        pipe.InitBuffer(tmpQueue, QUEUE_SIZE, (maxgroupid + 1) * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        uint32_t realNum = (blockIdx == usedCoreNum - 1) ? tailNum : perBlockSize;
        CopyIn(realNum);
        CountGroupElements(realNum);
        CopyToWorkGlobal();

        SyncAll<true>();

        ComputePrefixSum();
        GenerateOutputIndices(realNum);
        CopyOut(realNum);
    }

private:
    __aicore__ inline void CopyIn(uint32_t realNum)
    {
        AscendC::LocalTensor<int64_t> groupLocal = inQueueGroup.AllocTensor<int64_t>();
        DataCopyPad(groupLocal, groupGlobal, {1, static_cast<uint16_t>(realNum * sizeof(int64_t)), 0, 0}, {});
        inQueueGroup.EnQue(groupLocal);
    }

    __aicore__ inline void CountGroupElements(uint32_t realNum)
    {
        AscendC::LocalTensor<int64_t> groupLocal = inQueueGroup.DeQue<int64_t>();
        AscendC::LocalTensor<int32_t> cntLocal = countQueue.AllocTensor<int32_t>();

        for (int g = 0; g <= maxgroupid; ++g) {
            cntLocal.SetValue(g, 0);
        }

        for (uint32_t i = 0; i < realNum; ++i) {
            int64_t val = groupLocal.GetValue(i);
            if (val >= 0 && val <= maxgroupid) {
                int gid = static_cast<int32_t>(val);
                cntLocal.SetValue(gid, cntLocal.GetValue(gid) + 1);
            }
        }

        countQueue.EnQue(cntLocal);
        inQueueGroup.FreeTensor(groupLocal);
    }

    __aicore__ inline void CopyToWorkGlobal()
    {
        AscendC::LocalTensor<int32_t> cntLocal = countQueue.DeQue<int32_t>();

        DataCopyPad(gcounter[blockIdx * (maxgroupid + 1)],
                    cntLocal,
                    {1, static_cast<uint16_t>((maxgroupid + 1) * sizeof(int32_t)), 0, 0});
        countQueue.FreeTensor(cntLocal);
    }

    __aicore__ inline void ComputePrefixSum()
    {
        AscendC::LocalTensor<int32_t> prefixLocal = prefixQueue.AllocTensor<int32_t>();
        AscendC::LocalTensor<int32_t> tmpLocal = tmpQueue.AllocTensor<int32_t>();

        for (int g = 0; g <= maxgroupid; ++g) {
            prefixLocal.SetValue(g, 0);
        }

        for (uint32_t b = 0; b < blockIdx; ++b) {
            AscendC::DataCopyPad(tmpLocal,
                                 gcounter[b * (maxgroupid + 1)],
                                 {1, static_cast<uint16_t>((maxgroupid + 1) * sizeof(int32_t)), 0, 0},
                                 {});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            for (int g = 0; g <= maxgroupid; ++g) {
                prefixLocal.SetValue(g, prefixLocal.GetValue(g) + tmpLocal.GetValue(g));
            }
        }

        prefixQueue.EnQue(prefixLocal);
        tmpQueue.FreeTensor(tmpLocal);
    }

    __aicore__ inline void GenerateOutputIndices(uint32_t realNum)
    {
        CopyIn(realNum);
        LocalTensor<int64_t> groupLocal = inQueueGroup.DeQue<int64_t>();
        LocalTensor<int32_t> prefixLocal = prefixQueue.DeQue<int32_t>();
        LocalTensor<int64_t> outLocal = outQueueInds.AllocTensor<int64_t>();
        LocalTensor<int32_t> offsetLocal = offsetQueue.AllocTensor<int32_t>();

        for (int g = 0; g <= maxgroupid; ++g)
            offsetLocal.SetValue(g, 0);
        for (uint32_t i = 0; i < realNum; ++i) {
            int64_t val = groupLocal.GetValue(i);
            int64_t idx = -1;
            if (val >= 0 && val <= maxgroupid) {
                int gid = static_cast<int32_t>(val);
                idx = prefixLocal.GetValue(gid) + offsetLocal.GetValue(gid);
                offsetLocal.SetValue(gid, offsetLocal.GetValue(gid) + 1);
            }
            outLocal.SetValue(i, idx);
        }

        outQueueInds.EnQue(outLocal);
        inQueueGroup.FreeTensor(groupLocal);
        prefixQueue.FreeTensor(prefixLocal);
        offsetQueue.FreeTensor(offsetLocal);
    }

    __aicore__ inline void CopyOut(uint32_t realNum)
    {
        AscendC::LocalTensor<int64_t> outLocal = outQueueInds.DeQue<int64_t>();
        uint32_t actualbytes = realNum * sizeof(int64_t);
        uint32_t alignedbytes = AscendC::AlignUp(actualbytes, 32);
        uint32_t padding = alignedbytes - actualbytes;
        DataCopyPad(outGlobal, outLocal, {1, static_cast<uint16_t>(actualbytes), 0, static_cast<uint16_t>(padding)});
        outQueueInds.FreeTensor(outLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, QUEUE_SIZE> inQueueGroup;
    AscendC::TQue<AscendC::QuePosition::VECOUT, QUEUE_SIZE> outQueueInds;
    AscendC::TQue<AscendC::QuePosition::VECIN, QUEUE_SIZE> countQueue;
    AscendC::TQue<AscendC::QuePosition::VECIN, QUEUE_SIZE> prefixQueue;
    AscendC::TQue<AscendC::QuePosition::VECIN, QUEUE_SIZE> offsetQueue;
    AscendC::TQue<AscendC::QuePosition::VECIN, QUEUE_SIZE> tmpQueue;

    AscendC::GlobalTensor<int64_t> groupGlobal;
    AscendC::GlobalTensor<int64_t> outGlobal;
    AscendC::GlobalTensor<int32_t> gcounter;
    AscendC::GlobalTensor<int32_t> prefix;
    uint32_t usedCoreNum;
    uint32_t igNum;
    uint32_t loopTime;
    uint32_t tailNum;
    uint32_t tailSum;
    int32_t maxgroupid;
    uint32_t blockIdx;
    uint32_t perBlockSize;
    uint32_t blockNum;
    GM_ADDR workspace;
};

extern "C" __global__ __aicore__ void in_group_inds(__gm__ uint8_t *group_inds, __gm__ uint8_t *out_inds,
                                                    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    GM_ADDR usrworkspace = GetUserWorkspace(workspace);
    InGroupIndsKernel kernel;
    kernel.Init(group_inds,
                out_inds,
                usrworkspace,
                tiling_data.usedCoreNum,
                tiling_data.igNum,
                tiling_data.loopTime,
                tiling_data.tailNum,
                tiling_data.tailSum,
                tiling_data.perBlockSize,
                tiling_data.maxgroupid);
    kernel.Process();
}
