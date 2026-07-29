#!/bin/bash
set -e

# 获取当前 Python 环境的 site-packages 根目录
SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])" 2>/dev/null)

if [ -z "$SITE_PACKAGES" ]; then
    echo "错误：无法定位 site-packages，请检查 Python 环境是否正常。"
    exit 1
fi

echo "检测到 site-packages 路径: $SITE_PACKAGES"

# 校验 PyTorch 版本
TORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])" 2>/dev/null)
if [ "$TORCH_VERSION" != "2.7.1" ]; then
    echo "错误：当前 PyTorch 版本为 $TORCH_VERSION，本补丁仅支持 2.7.1 版本。"
    exit 1
fi
echo "✅ PyTorch 版本校验通过: $TORCH_VERSION"

# 切换到 site-packages
cd "$SITE_PACKAGES"

# 确定 patch 文件路径（假设与脚本同目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="$SCRIPT_DIR/ascend_affinity.patch"

if [ ! -f "$PATCH_FILE" ]; then
    echo "错误：找不到 patch 文件 $PATCH_FILE"
    exit 1
fi

echo "正在应用补丁: $PATCH_FILE ..."

# 先试运行（dry-run）检查是否可打
if patch -p1 --dry-run < "$PATCH_FILE" > /dev/null 2>&1; then
    echo "试运行通过，正在正式应用..."
    patch -p1 < "$PATCH_FILE"
    echo "✅ 补丁应用成功！"
else
    echo "⚠️ 试运行失败。可能补丁已应用，或代码版本不匹配。"
    echo "尝试强制反向检查（检查是否已打补丁）..."
    if patch -p1 -R --dry-run < "$PATCH_FILE" > /dev/null 2>&1; then
        echo "补丁似乎已应用，无需重复操作。"
        exit 0
    else
        echo "❌ 补丁无法应用，请确认代码版本是否与 patch 匹配。"
        echo "如果版本差异较大，建议改用 Python 字符串替换脚本（之前提供过）。"
        exit 1
    fi
fi