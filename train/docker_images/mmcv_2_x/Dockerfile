# 构建的新镜像所基于的基础镜像
FROM swr.cn-southwest-2.myhuaweicloud.com/atelier/pytorch_ascend:pytorch_2.7.1-cann_8.3.rc1-py_3.11-hce_2.0.2509-aarch64-snt9b23-20251119122703-d180abf


# 拷贝脚本
# 需要先在宿主机上准备镜像安装所需部分依赖，拷贝到Dockerfile同级目录下
COPY ./common_pkg/ /home/ma-user/train_support/common_pkg/
# 需要先在宿主机上将驱动拷贝到Dockerfile同级目录下 cp -r /usr/local/Ascend/driver/ ./driver/
COPY ./driver/ /usr/local/Ascend/driver/

# 初始化
USER root
# 配置 PIP 源
RUN echo "export PIP_INDEX_URL=xxx" >> ~/.bashrc && \
    echo "export PIP_TRUSTED_HOST=xxx" >> ~/.bashrc

RUN echo "export TMOUT=0" >> ~/.bashrc && \
    echo "export HISTSIZE=100000" >> ~/.bashrc && \
    source ~/.bashrc && \
    conda create -n npu_train_cann_83 --clone PyTorch-2.7.1 && \
    echo "conda activate npu_train_cann_83" >> ~/.bashrc && \
    conda activate npu_train_cann_83 && \
    cd /home/ma-user/train_support/common_pkg/ && \
    git config --global http.sslVerify false && \
    sh install_dependency.sh