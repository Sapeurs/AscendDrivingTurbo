from setuptools import setup, find_namespace_packages

setup(
    name="ascend_adapter_xingche",
    version="0.1.3.2",
    packages=find_namespace_packages(where="project", include=["ascend_adapter_xingche", "ascend_adapter_xingche.*"]),
    package_dir={"": "project"},
    entry_points={
        "driving_model.platform_plugins": [
            "ascend_adapter_for_xingche = ascend_adapter_xingche:register_patch"  # noqa
        ],
    },
)
