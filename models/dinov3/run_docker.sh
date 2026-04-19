#!/bin/bash

IMAGE_NAME="dinov3-npu:v1.0 "          
CONTAINER_NAME=$1                    

docker run -itd \
   --privileged=true \
   -u root \
   --device=/dev/davinci5 \
   --device=/dev/davinci_manager \
   --device=/dev/devmm_svm \
   --device=/dev/hisi_hdc \
   -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
   -v /usr/local/dcmi:/usr/local/dcmi \
   -v /etc/ascend_install.info:/etc/ascend_install.info \
   -v /sys/fs/cgroup:/sys/fs/cgroup:ro \
   -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
   -v /usr/bin/hccn_tool:/usr/bin/hccn_tool \
   --shm-size 1024g \
   --net=host \
   --name ${CONTAINER_NAME} \
   ${IMAGE_NAME} \
   /bin/bash