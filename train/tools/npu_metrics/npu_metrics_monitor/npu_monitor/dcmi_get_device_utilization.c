/* Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved. */

#include <stdio.h>
#include "dcmi_interface_api.h"

int main(int argc, char **argv)
{
    int ret;

    ret = dcmi_init();
    if (ret != DCMI_OK) {
        printf("dcmi_init failed, code: %d\n", ret);
        return ret;
    }

    int card_num = 0;
    int card_id_list[MAX_CARD_NUM] = {0};
    ret = dcmi_get_card_list(&card_num, card_id_list, MAX_CARD_NUM);
    if (ret != DCMI_OK) {
        printf("dcmi_get_card_list failed, code: %d\n", ret);
        return ret;
    }

    int device_id_max = 0;
    int mcu_id = 0;
    int cpu_id = 0;
    unsigned int aicore_rate = 0;
    unsigned int npu_rate = 0;
    unsigned int hbm_bandwidth_rate = 0;

    for (int i = 0; i < card_num; i++) {
        dcmi_get_device_id_in_card(card_id_list[i], &device_id_max, &mcu_id, &cpu_id);
        for (int j = 0; j < device_id_max; j++) {
            ret = dcmi_get_device_utilization_rate(card_id_list[i], j, DCMI_UTILIZATION_RATE_NPU, &npu_rate);
            if (ret != DCMI_OK) {
                printf("dcmi_get_device_utilization_rate DCMI_UTILIZATION_RATE_NPU failed, code: %d\n", ret);
                return ret;
            }

            ret = dcmi_get_device_utilization_rate(card_id_list[i], j, DCMI_UTILIZATION_RATE_AICORE, &aicore_rate);
            if (ret != DCMI_OK) {
                printf("dcmi_get_device_utilization_rate DCMI_UTILIZATION_RATE_AICORE failed, code: %d\n", ret);
                return ret;
            }

            ret = dcmi_get_device_utilization_rate(card_id_list[i], j, DCMI_UTILIZATION_RATE_HBM_BANDWIDTH, &hbm_bandwidth_rate);
            if (ret != DCMI_OK) {
                printf("dcmi_get_device_utilization_rate DCMI_UTILIZATION_RATE_HBM_BANDWIDTH failed, code: %d\n", ret);
                return ret;
            }

            printf("card_id[%d] device_id[%d] npu_rate[%u] aicore_rate[%u] hbm_bandwidth_rate[%u]\n", card_id_list[i], j, npu_rate, aicore_rate, hbm_bandwidth_rate);
        }
    }

    return 0;
}