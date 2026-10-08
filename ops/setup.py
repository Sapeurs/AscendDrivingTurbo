#!/usr/bin/env python3
"""
setup.py - ad_driving wheel 打包配置

用法:
    python3 setup.py bdist_wheel
    python3 setup.py clean

生成的 wheel 包位于 dist/ 目录下。
"""

import os
import sys
import subprocess
from setuptools import setup, find_packages, Distribution
from wheel.bdist_wheel import bdist_wheel

# ============================================================
# 版本信息
# ============================================================
BASE_VERSION = "1.0.0"

def get_git_commit():
    """获取当前 git commit 短哈希"""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL
        ).decode().strip()
        return commit
    except Exception:
        return None

_commit = get_git_commit()
VERSION = f"{BASE_VERSION}+git{_commit}" if _commit else BASE_VERSION

PACKAGE_NAME = "ad_driving"
DESCRIPTION = "Ascend NPU operator extensions for autonomous driving (ad_driving)"

# ============================================================
# 强制 wheel 为平台特定包（非 pure Python）
# ============================================================
class BinaryDistribution(Distribution):
    """标记为包含二进制扩展的发行版"""
    def has_ext_modules(self):
        return True


class PlatformWheel(bdist_wheel):
    """强制 wheel 使用实际 Python 版本标签（cp312-cp312 等）"""
    def get_tag(self):
        python, abi, plat = super().get_tag()
        python = f"cp{sys.version_info.major}{sys.version_info.minor}"
        abi = python
        return python, abi, plat


# ============================================================
# 自定义 build 命令：先执行 CMake 编译
# ============================================================
class CMakeBuild(bdist_wheel):
    """在打包前触发 CMake 编译（三个 stage）"""

    def run(self):
        # 调用项目已有的 build.sh（若存在），否则报错
        build_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build.sh")
        if not os.path.exists(build_script):
            raise RuntimeError(
                f"build.sh not found at {build_script}. "
                "Please run the CMake build first, or place build.sh in project root."
            )

        # 检查关键产物是否存在
        root = os.path.dirname(os.path.abspath(__file__))
        required = [
            os.path.join(root, "packages", "vendors", "customize"),
            os.path.join(root, "ad_driving"),
        ]
        for p in required:
            if not os.path.exists(p):
                raise RuntimeError(
                    f"Required build output not found: {p}. "
                    "Please run 'bash build.sh' before packaging."
                )

        # 确保 _C.so 已软链到 ad_driving/
        mx_dir = os.path.join(root, "ad_driving")
        for f in os.listdir(root):
            if f.startswith("_C") and f.endswith(".so"):
                src = os.path.join(root, f)
                dst = os.path.join(mx_dir, f)
                if not os.path.exists(dst):
                    os.symlink(os.path.relpath(src, mx_dir), dst)

        super().run()


# ============================================================
# setup 配置
# ============================================================
setup(
    name=PACKAGE_NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description="DrivingSDK for Ascend NPU: operator and model acceleration library.",
    author="OmniDriveOps",
    license="Apache-2.0",

    # 包发现：ad_driving 及其子包
    packages=find_packages(include=["ad_driving", "ad_driving.*"]),

    # 包含非 Python 文件（.so、算子包、配置等）
    package_data={
        "ad_driving": [
            "*.so",
            "ops/**/*",
            "modules/**/*",
            "dataset/**/*",
            "patcher/**/*",
        ],
    },
    include_package_data=True,

    # 平台特定包（含二进制）
    distclass=BinaryDistribution,
    cmdclass={
        "bdist_wheel": CMakeBuild,
    },
    zip_safe=False,

    # 运行时依赖
    install_requires=[
        "torch",
        "torch_npu",
    ],

    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: POSIX :: Linux",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
)
