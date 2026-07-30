#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
test_ascend_env.py - 昇腾环境变量工具单元测试

覆盖核心模块 ascend_env_core.py 的关键逻辑：
    - 健康检查（枚举/范围/格式/文件存在性）
    - 冲突检测
    - 组合缺失检测
    - 场景自动匹配
    - 快照保存与对比
    - 文档自动生成

运行方式：
    python3 test_ascend_env.py
或：
    python3 -m pytest test_ascend_env.py

无第三方依赖，纯标准库 unittest。
"""

import os
import sys
import json
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ascend_env_core as core


class TestEnvHealthCheck(unittest.TestCase):
    """环境变量健康检查测试"""

    def setUp(self):
        # 保存原始环境，测试后恢复
        self._saved = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved)

    def test_enum_valid(self):
        state, _ = core.check_env_health("TASK_QUEUE_ENABLE", "2")
        self.assertEqual(state, core.STATE_OK)

    def test_enum_invalid(self):
        state, msg = core.check_env_health("TASK_QUEUE_ENABLE", "9")
        self.assertEqual(state, core.STATE_ERROR)
        self.assertIn("取值非法", msg)

    def test_range_valid(self):
        state, _ = core.check_env_health("HCCL_RDMA_SL", "4")
        self.assertEqual(state, core.STATE_OK)

    def test_range_overflow(self):
        state, msg = core.check_env_health("HCCL_RDMA_SL", "99")
        self.assertEqual(state, core.STATE_ERROR)
        self.assertIn("超出范围", msg)

    def test_range_non_int(self):
        state, _ = core.check_env_health("HCCL_RDMA_SL", "abc")
        self.assertEqual(state, core.STATE_ERROR)

    def test_format_valid(self):
        state, _ = core.check_env_health("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
        self.assertEqual(state, core.STATE_OK)

    def test_format_invalid(self):
        state, _ = core.check_env_health("PYTORCH_NPU_ALLOC_CONF", "bad_format")
        self.assertEqual(state, core.STATE_ERROR)

    def test_unset(self):
        state, _ = core.check_env_health("ACLNN_CACHE_LIMIT", "")
        self.assertEqual(state, core.STATE_UNSET)

    def test_file_exists_ok(self):
        state, _ = core.check_env_health("LD_PRELOAD", "/bin/ls")
        self.assertEqual(state, core.STATE_OK)

    def test_file_exists_missing(self):
        state, msg = core.check_env_health("LD_PRELOAD", "/nonexistent/lib.so")
        self.assertEqual(state, core.STATE_ERROR)
        self.assertIn("文件不存在", msg)

    def test_unregistered_env(self):
        state, _ = core.check_env_health("NOT_REGISTERED", "x")
        self.assertEqual(state, core.STATE_INFO)


class TestConflictDetection(unittest.TestCase):
    """冲突配置检测测试"""

    def test_launch_blocking_vs_task_queue(self):
        envs = {"ASCEND_LAUNCH_BLOCKING": "1", "TASK_QUEUE_ENABLE": "2"}
        conflicts = core.detect_conflicts(envs)
        names = [c["name"] for c in conflicts]
        self.assertTrue(any("流水线" in n for n in names))

    def test_no_conflict_when_unset(self):
        envs = {"ASCEND_LAUNCH_BLOCKING": "", "TASK_QUEUE_ENABLE": "2"}
        conflicts = core.detect_conflicts(envs)
        self.assertFalse(conflicts)

    def test_device_visibility_conflict(self):
        envs = {"ASCEND_RT_VISIBLE_DEVICES": "0,1", "ASCEND_DEVICE_ID": "5"}
        conflicts = core.detect_conflicts(envs)
        self.assertTrue(any("可见设备" in c["name"] or "设备" in c["name"] for c in conflicts))

    def test_preload_conflict(self):
        envs = {"LD_PRELOAD": "/lib/tcmalloc.so:/lib/jemalloc.so"}
        conflicts = core.detect_conflicts(envs)
        self.assertTrue(any("分配器" in c["name"] for c in conflicts))


class TestComboDetection(unittest.TestCase):
    """组合缺失检测测试"""

    def test_incomplete_rdma(self):
        envs = {"HCCL_RDMA_TIMEOUT": "20", "HCCL_RDMA_RETRY_CNT": ""}
        incomplete = core.detect_incomplete_combinations(envs)
        names = [i["name"] for i in incomplete]
        self.assertIn("RDMA 容错", names)

    def test_complete_combo_not_reported(self):
        envs = {"HCCL_RDMA_TIMEOUT": "20", "HCCL_RDMA_RETRY_CNT": "7",
                "HCCL_RDMA_TC": "132", "HCCL_RDMA_SL": "4"}
        incomplete = core.detect_incomplete_combinations(envs)
        self.assertEqual(incomplete, [])

    def test_all_unset_not_reported(self):
        envs = {k: "" for k in core.ENV_REGISTRY}
        incomplete = core.detect_incomplete_combinations(envs)
        self.assertEqual(incomplete, [])


class TestMatchProfile(unittest.TestCase):
    """场景自动匹配测试"""

    def test_match_train_full(self):
        envs = dict(core.SCENE_PROFILES["train"]["envs"])
        results = core.match_profile(envs)
        self.assertEqual(results[0]["profile"], "train")
        self.assertGreater(results[0]["match_score"], 0.99)

    def test_match_empty_environment(self):
        envs = {k: "" for k in core.ENV_REGISTRY}
        results = core.match_profile(envs)
        self.assertEqual(results[0]["match_score"], 0.0)


class TestSnapshot(unittest.TestCase):
    """快照保存与对比测试"""

    def test_save_and_load_snapshot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = core.save_snapshot(output_path=os.path.join(tmpdir, "s.json"), label="t")
            self.assertTrue(os.path.exists(path))
            snap = core.load_snapshot(path)
            self.assertEqual(snap["meta"]["label"], "t")

    def test_compare_snapshots_diff(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 快照1：空
            os.environ["ACLNN_CACHE_LIMIT"] = ""
            p1 = core.save_snapshot(output_path=os.path.join(tmpdir, "s1.json"))
            # 快照2：设置值
            os.environ["ACLNN_CACHE_LIMIT"] = "100000"
            p2 = core.save_snapshot(output_path=os.path.join(tmpdir, "s2.json"))
            diffs = core.compare_snapshots(p1, p2)
            self.assertTrue(any(d["env"] == "ACLNN_CACHE_LIMIT" for d in diffs))
            # 恢复
            os.environ["ACLNN_CACHE_LIMIT"] = ""

    def test_compare_identical_snapshots(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = core.save_snapshot(output_path=os.path.join(tmpdir, "s1.json"))
            p2 = core.save_snapshot(output_path=os.path.join(tmpdir, "s2.json"))
            diffs = core.compare_snapshots(p1, p2)
            self.assertEqual(diffs, [])

    def test_load_missing_file_raises(self):
        with self.assertRaises(core.AscendEnvError):
            core.load_snapshot("/nonexistent/snapshot.json")


class TestExportProfile(unittest.TestCase):
    """当前环境导出测试"""

    def test_export_writes_json(self):
        os.environ["ACLNN_CACHE_LIMIT"] = "100000"
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                path = core.export_current_profile(
                    output_path=os.path.join(tmpdir, "custom.json"),
                    name="custom",
                    description="test"
                )
                with open(path) as f:
                    data = json.load(f)
                self.assertEqual(data["name"], "custom")
                self.assertEqual(data["envs"]["ACLNN_CACHE_LIMIT"], "100000")
        finally:
            del os.environ["ACLNN_CACHE_LIMIT"]


class TestGenDoc(unittest.TestCase):
    """文档自动生成测试"""

    def test_generate_doc_contains_sections(self):
        doc = core.generate_reference_doc()
        self.assertIn("环境变量分类总览", doc)
        self.assertIn("组合使用规则", doc)
        self.assertIn("冲突与互斥规则", doc)
        self.assertIn("场景推荐配置", doc)
        self.assertIn("风险与注意事项", doc)

    def test_generate_doc_includes_all_envs(self):
        doc = core.generate_reference_doc()
        for key in core.ENV_REGISTRY:
            self.assertIn(key, doc)


class TestInconsistencies(unittest.TestCase):
    """跨场景不一致检测测试"""

    def test_detect_known_inconsistency(self):
        incs = core.detect_inconsistencies()
        env_names = [i["env"] for i in incs]
        self.assertIn("ACLNN_CACHE_LIMIT", env_names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
