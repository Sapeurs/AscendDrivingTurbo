# 1.编译安装 MMCV 1.x（NPU 适配）
# 说明：mmcv 1.x 官方只提供源码分支，需先 git clone -b 1.x 后放入 mmcv/ 目录
yum install -y numactl
cd /home/ma-user/train_support/common_pkg
pip uninstall mmcv mmcv-lite -y
# mmcv 1.x 的 C 扩展按 numpy 1.x 的 ABI 编译，编译前先降级
pip install "numpy<2"
cd mmcv
pip install -r requirements/runtime.txt
pip install ninja==1.13.0
MMCV_WITH_OPS=1 MAX_JOBS=8 FORCE_NPU=1 python setup.py build_ext
MMCV_WITH_OPS=1 MAX_JOBS=8 FORCE_NPU=1 python setup.py develop
python -c "import mmcv; print('mmcv', mmcv.__version__)"
echo '=============mmcv 1.x installed==============='
 
 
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
 
 
# 4.修改环境初始脚本
cd /home/ma-user/train_support/common_pkg
bash npu_env_init.sh
echo '=============npu_env_init==============='
 
 
# 5.修改 pyntcloud
sed -i '110s/fromstring/frombuffer/' /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/pyntcloud/io/pcd.py
echo '========> pyntcloud/io/pcd.py 110'
sed -n '110p' /home/ma-user/anaconda3/envs/npu_train_cann_83/lib/python3.11/site-packages/pyntcloud/io/pcd.py
echo '=============pyntcloud==============='


pip install torch_geometric==2.7.0
pip install torch-scatter --no-build-isolation --no-cache-dir
pip install torchmetrics==1.8.2
