#!/bin/bash
# env_need
pip install nuscenes-devkit==1.2.0
pip install lmdb==1.5.1
pip install zstandard==0.23.0
pip install pyproj==3.7.0
pip install open3d==0.18.0
pip install peft==0.17.1
pip install python-lzf==0.2.6
pip install trimesh==4.5.3
pip install gymnasium==1.0.0
pip install terminaltables==3.1.10
pip install torchdata==0.11.0
 
# Install pre-commit requirements
pip install pre-commit==3.5.0 pre-commit-hooks==5.0.0 yapf==0.43.0 flake8==7.1.2 black==24.8.0 darker==2.1.1 codespell==2.4.1 isort==5.13.2 mdformat==0.7.17 docformatter==1.7.5 autoflake==2.3.1 pyupgrade==3.16.0 beautysh==6.2.1
# install onnx library
pip install diffusers einops onnx onnxruntime onnxsim redis mmh3
pip install protobuf==6.31.0  
pip install grpcio==1.73.1   
pip install shapely==2.0.2  
pip install gitpython    
######## todo
pip install cafs_pylance==0.0.22
pip install cafs_os_python_sdk_s3==1.4.10
pip install pyntcloud
pip install timeout_decorator
pip install prometheus_client
pip install tabulate
pip install dataclasses_json
pip install albumentations==2.0.8
pip install typing_extensions==4.15.0
pip install rtree
pip install memory_profiler
 
 
pip install ai_infra_tools==0.2.0
pip install torchdata torch-geometric torch_scatter torchmetrics

pip install av==17.0.1
pip install numcodecs -i https://gaia.changan.com.cn/mirrors/pypi/simple --trusted-host=gaia.changan.com.cn
pip install zarr -i https://gaia.changan.com.cn/mirrors/pypi/simple --trusted-host=gaia.changan.com.cn
pip install numpy==1.26.3