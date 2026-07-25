# 1.编译安装 MMCV 2.2.0
pip install torch-npu==2.5.1.post1
yum install -y numactl
cd /home/ma-user/train_support/common_pkg
pip uninstall mmcv -y
cd mmcv
pip install -r requirements/runtime.txt
pip install ninja==1.13.0
MMCV_WITH_OPS=1 MAX_JOBS=8 FORCE_NPU=1 python setup.py build_ext
MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py develop
pip show mmcv    # Version: 2.2.0
echo '=============mmcv installed==============='


# 2.安装 mx-driving
cd /home/ma-user/train_support/common_pkg
pip uninstall mx-driving -y    # 卸载旧版本
cd DrivingSDK
pip install -r requirements.txt
umask 0027
bash ci/build.sh --python=3.11
pip install dist/*.whl
pip show mx-driving    # Version: 1.0.0+gitff94968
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
pip install mxnet==1.9.1
sed -i '37c\bool = onp.bool_' /home/ma-user/anaconda3/envs/npu_train/lib/python3.11/site-packages/mxnet/numpy/utils.py
echo '========> mxnet/numpy/utils.py 37'
sed -n '37p' /home/ma-user/anaconda3/envs/npu_train/lib/python3.11/site-packages/mxnet/numpy/utils.py
echo '=============mxnet installed==============='


# 4.修改 mmengine
cd /home/ma-user/train_support/common_pkg
cp mmengine/runner.py /home/ma-user/anaconda3/envs/npu_train/lib/python3.11/site-packages/mmengine/runner/runner.py
echo '=============mmengine changed==============='


# 5.安装环境初始脚本
cd /home/ma-user/train_support/common_pkg
bash npu_env_init.sh
echo '=============npu_env_init==============='


# 6.修改 pyntcloud
sed -i '110s/fromstring/frombuffer/' /home/ma-user/anaconda3/envs/npu_train/lib/python3.11/site-packages/pyntcloud/io/pcd.py
echo '========> pyntcloud/io/pcd.py 110'
sed -n '110p' /home/ma-user/anaconda3/envs/npu_train/lib/python3.11/site-packages/pyntcloud/io/pcd.py
echo '=============pyntcloud==============='


cd /home/ma-user/train_support/common_pkg/ascend_adapter_twostage
pip install .
echo '=============ascend_adapter_twostage installed==============='

# 建软连接，如下：
# ln -s /mnt/sfs_turbo_twostage/ /mnt/vepfs4
# ln -s /mnt/sfs_turbo_twostage/ /mnt/vepfs
# ln -s /mnt/sfs_turbo_twostage/ /mnt/pfs-am
# echo '=============soft link==============='


# 绑核
cd /home/ma-user/train_support/common_pkg
cp cpu_pinning/local_elastic_agent.py /home/ma-user/anaconda3/envs/npu_train/lib/python3.11/site-packages/torch/distributed/elastic/agent/server/
cp cpu_pinning/worker.py /home/ma-user/anaconda3/envs/npu_train/lib/python3.11/site-packages/torchdata/stateful_dataloader/
echo '=============cpu pinning changed==============='