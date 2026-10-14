#include "GruFp32.cpp"

extern "C" __global__ __aicore__ void gru(
    GM_ADDR input, GM_ADDR h0, GM_ADDR ih_weight, GM_ADDR hh_weight, GM_ADDR ih_bias, GM_ADDR hh_bias,
    GM_ADDR h_prev, GM_ADDR z, GM_ADDR r, GM_ADDR n, GM_ADDR n2,
    GM_ADDR outputY, GM_ADDR outputHn, GM_ADDR workspace, GM_ADDR gruTiling) {

    GET_TILING_DATA(tiling_data, gruTiling);
    const GruTilingData* __restrict tilingData = &tiling_data;
    const TCubeTiling* __restrict inputMMTiling = &(tilingData->inputMMParam);
    const TCubeTiling* __restrict hiddenMMTiling = &(tilingData->hiddenMMParam);

    GruMmSplitNDNDFP32<float> gruOp;
    REGIST_MATMUL_OBJ(&gruOp.pipe, GetSysWorkSpacePtr(), gruOp.inputMM, inputMMTiling, gruOp.hiddenMM, hiddenMMTiling);

    gruOp.Init(input, h0, ih_weight, hh_weight, ih_bias, hh_bias, 
        h_prev, z, r, n, n2, outputY, outputHn, &tiling_data, workspace);
    gruOp.Process();
}