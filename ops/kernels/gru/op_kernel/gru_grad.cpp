#include "GruGradFp32.cpp"

extern "C" __global__ __aicore__ void gru_grad(
    GM_ADDR grad_output, GM_ADDR grad_hn, 
    GM_ADDR input, GM_ADDR h0, GM_ADDR ih_weight, GM_ADDR hh_weight, GM_ADDR ih_bias, GM_ADDR hh_bias, 
    GM_ADDR h_prev, GM_ADDR z, GM_ADDR r, GM_ADDR n, GM_ADDR n2,
    GM_ADDR grad_input, GM_ADDR grad_h0, GM_ADDR grad_weights_ih, 
    GM_ADDR grad_weights_hh, GM_ADDR grad_weights_bi, GM_ADDR grad_weights_bh, GM_ADDR d_gates_ih, GM_ADDR d_gates_hh, 
    GM_ADDR workspace, GM_ADDR gruGradTiling) {
    GET_TILING_DATA(tiling_data, gruGradTiling);
    const GruGradTilingData* __restrict tilingData = &tiling_data;
    const TCubeTiling* __restrict gradLayerOutMMParam = &(tilingData->gradLayerOutMMParam);
    const TCubeTiling* __restrict gradWiLayerMMParam = &(tilingData->gradWiLayerMMParam);
    const TCubeTiling* __restrict gradWhMMParam = &(tilingData->gradWhMMParam);
    const TCubeTiling* __restrict gradHSeqMMParam = &(tilingData->gradHSeqMMParam);

    GruGardMmSplitNDNDFP32<float> gruOp;
    REGIST_MATMUL_OBJ(&gruOp.pipe, GetSysWorkSpacePtr(), 
        gruOp.gradLayerOutMM, gradLayerOutMMParam, gruOp.gradHSeqMM, gradHSeqMMParam,
        gruOp.gradWiLayerMM, gradWiLayerMMParam, gruOp.gradWhMM, gradWhMMParam
    );

    gruOp.Init(grad_output, grad_hn, input, h0, ih_weight, hh_weight, ih_bias, hh_bias, h_prev, z, r, n, n2,
        grad_input, grad_h0, grad_weights_ih, grad_weights_hh, grad_weights_bi, grad_weights_bh, d_gates_ih, d_gates_hh,
        &tiling_data, workspace
    );
    gruOp.Process();

}