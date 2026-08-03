NPU_MONITOR_LOCAL_PATH=~/monitor
cd ${NPU_MONITOR_LOCAL_PATH}/npu_monitor

# 编译生成dcmi_get_device_utilization，用于获取npu指标
if [ ! -f "dcmi_get_device_utilization" ]; then
    if [ -f "/usr/local/Ascend/driver/lib64/driver/libdcmi.so" ]; then
        gcc dcmi_get_device_utilization.c /usr/local/Ascend/driver/lib64/driver/libdcmi.so -o dcmi_get_device_utilization -I /usr/local/Ascend/driver/include
    else
        echo "can not find libdcmi.so, the node may not use npu"
    fi
fi
chmod 777 dcmi_get_device_utilization

pkill -f npu_utilizatiion_monitor.py
echo "npu monitor start, log file at ~/monitor/npu_utilization_monitor.log"
python npu_utilizatiion_monitor.py --rank_table /home/ma-user/global_ranktable.json --deploy_type pd_split > ~/monitor/npu_utilizatiion_monitor.log 2>&1 &
