# 1.编译安装 MMCV 2.2.0
pip install torch-npu==2.7.1
yum install -y numactl
cd /home/ma-user/train_support/common_pkg
pip uninstall mmcv -y
cd mmcv
pip install -r requirements/runtime.txt
pip install ninja==1.13.0
MMCV_WITH_OPS=1 MAX_JOBS=8 FORCE_NPU=1 pip install -e . --no-build-isolation
pip show mmcv    # Version: 2.2.0
echo '=============mmcv installed==============='
 
 
# 2.安装 mx-driving
cd /home/ma-user/train_support/common_pkg
cd DrivingSDK
pip install -r requirements.txt
umask 0027
pip uninstall mx-driving -y    # 卸载旧版本
bash ci/build.sh --python=3.11
pip3 install dist/*.whl
pip show mx-driving
echo '=============mx-driving installed==============='
 
 
# 安装mx_driving_cloud
cd /home/ma-user/train_support/common_pkg
pip install mx-driving-cloud/*.whl
pip show mx-driving-cloud
echo '=============mx-driving-cloud installed==============='

# 安装cloud_turbo_ops
cd /home/ma-user/train_support/common_pkg
bash cloud_turbo_ops/*.run
pip install cloud_turbo_ops/*.whl
pip show cloud_turbo_ops
echo '=============cloud_turbo_ops installed==============='
 
 
# 3.安装mxnet
cd /home/ma-user/train_support/common_pkg
pip install mxnet==1.9.1
sed -i '37c\bool = onp.bool_' /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/mxnet/numpy/utils.py
echo '========> mxnet/numpy/utils.py 37'
sed -n '37p' /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/mxnet/numpy/utils.py
echo '=============mxnet installed==============='
 
 
# 4.修改 mmengine
cd /home/ma-user/train_support/common_pkg
cp mmengine/runner.py /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/mmengine/runner/runner.py
echo '=============mmengine changed==============='
 
 
# 5.修改环境初始脚本
cd /home/ma-user/train_support/common_pkg
bash npu_env_init.sh
echo '=============npu_env_init==============='
 
 
# 6.修改 pyntcloud
sed -i '110s/fromstring/frombuffer/' /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/pyntcloud/io/pcd.py
echo '========> pyntcloud/io/pcd.py 110'
sed -n '110p' /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/pyntcloud/io/pcd.py
echo '=============pyntcloud==============='
 
 
cd /home/ma-user/train_support/common_pkg/ascend_adapter_twostage
pip install .
echo '=============ascend_adapter_twostage installed==============='
 

# 建软连接
ln -s /mnt/sfs_turbo_twostage/ /mnt/vepfs4
ln -s /mnt/sfs_turbo_twostage/ /mnt/vepfs
ln -s /mnt/sfs_turbo_twostage/ /mnt/pfs-am
echo '=============soft link==============='
 

# 绑核
cd /home/ma-user/train_support/common_pkg
cp cpu_pinning/local_elastic_agent.py /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/torch/distributed/elastic/agent/server/
cp cpu_pinning/worker.py /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/torchdata/stateful_dataloader/

#适配cann8.3
pip install torch_geometric==2.7.0 -i https://gaia.changan.com.cn/mirrors/pypi/simple --trusted-host=gaia.changan.com.cn
pip install torch-scatter --no-build-isolation --no-cache-dir
pip install torchmetrics==1.8.2 -i https://gaia.changan.com.cn/mirrors/pypi/simple --trusted-host=gaia.changan.com.cn
