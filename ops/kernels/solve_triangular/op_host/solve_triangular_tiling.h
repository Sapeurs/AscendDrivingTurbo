/**
 * @file SolveTriangular_tiling.h
 * @brief SolveTriangular算子的Tiling数据结构定义
 * @description 用于求解三角线性方程组 AX=B 或 XA=B
 */

#ifndef SOLVE_TRIANGULAR_TILING_H
#define SOLVE_TRIANGULAR_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SolveTriangularTilingData)
// ==================== 基本形状参数 ====================
// 批次大小
TILING_DATA_FIELD_DEF(uint32_t, batchSize);
// 三角矩阵A的维度 n x n
TILING_DATA_FIELD_DEF(uint32_t, matrixN);
// 矩阵B的列数 k (B: n x k 或 k x n)
TILING_DATA_FIELD_DEF(uint32_t, matrixK);

// ==================== 算法控制参数 ====================
// upper: 1表示上三角，0表示下三角
TILING_DATA_FIELD_DEF(uint32_t, isUpper);
// unitriangular: 1表示对角线假定为1，0表示使用实际对角线值
TILING_DATA_FIELD_DEF(uint32_t, isUnitriangular);

// ==================== 多核切分参数 ====================
// 总核数
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
// 每个核处理的基础batch数量
TILING_DATA_FIELD_DEF(uint32_t, batchPerCore);
// 余数：前batchRemainder个核多处理1个batch
TILING_DATA_FIELD_DEF(uint32_t, batchRemainder);
// 单次循环处理的batch数量
TILING_DATA_FIELD_DEF(uint32_t, singleLoopTask);

// ==================== 内存对齐参数 ====================
// 对齐后的N维度（32字节对齐）
TILING_DATA_FIELD_DEF(uint32_t, alignedN);
// 对齐后的K维度（32字节对齐）
TILING_DATA_FIELD_DEF(uint32_t, alignedK);

END_TILING_DATA_DEF;

// 注册TilingData结构体
REGISTER_TILING_DATA_CLASS(SolveTriangular, SolveTriangularTilingData)

}  // namespace optiling

#endif  // SOLVE_TRIANGULAR_TILING_H