"""EvalScope 子进程引导脚本：由运行器以 `py task_entry.py --run <config.json>` 拉起。

两种模式：
    --prepare <tag>   预下载数据集（借 evalscope 官方数据加载器，写入 ModelScope 缓存）
    --run <cfg.json>  执行任务配置（多模型顺序评测，共享 work_dir）

独立于引擎进程运行的原因：run_task 是阻塞调用，且需要干净的重依赖导入环境。
"""
import json
import os
import sys
import tempfile
from pathlib import Path


def _relax_ssl_for_corporate_network() -> None:
    """放宽子进程的 SSL 证书校验（自签名证书环境）。

    必须同时处理：
      1) ssl 模块默认上下文（影响 stdlib urllib）
      2) requests 模块（独立 SSL 栈 + certifi CA，必须 patch 模块级快捷函数 + Session.request + Session.send）
      3) urllib3 PoolManager._new_pool（requests 底层 HTTP 连接池）
      4) httpx Client + AsyncClient
    如需恢复严格校验：设 EVALHUB_STRICT_SSL=1。
    """
    import os
    if os.environ.get("EVALHUB_STRICT_SSL") == "1":
        return

    # --- 1) stdlib urllib ---
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context

    # --- 2) requests + urllib3：全局关掉 SSL 证书校验 ---
    # 不 patch PoolManager._new_pool（不同版本签名差异大），改 patch 所有 SSL 上下文的入口
    # urllib3.util.ssl_.create_urllib3_context —— requests/huggingface_hub/modelscope
    # 底层所有 HTTPS 连接最终都走这个函数创建 SSLContext
    try:
        import requests
        import requests.api as _req_api
        import requests.sessions as _req_sessions
        import urllib3
        import urllib3.util.ssl_ as _urllib3_ssl

        # patch create_urllib3_context：SSLContext 直接 CERT_NONE + 禁用 hostname 校验
        _orig_create_ctx = _urllib3_ssl.create_urllib3_context

        def _patched_create_ctx(*args, **kwargs):
            ctx = _orig_create_ctx(*args, **kwargs)
            ctx.check_hostname = False
            ctx.verify_mode = 0  # ssl.CERT_NONE
            return ctx

        _urllib3_ssl.create_urllib3_context = _patched_create_ctx
        urllib3.util.ssl_.create_urllib3_context = _patched_create_ctx

        # Session.request + 模块级快捷函数（双重保险，防止 SDK 绕过）
        _orig_session_request = _req_sessions.Session.request

        def _no_verify_session_request(self, method, url, **kwargs):
            kwargs.setdefault("verify", False)
            return _orig_session_request(self, method, url, **kwargs)

        _req_sessions.Session.request = _no_verify_session_request
        requests.Session.request = _no_verify_session_request

        for _name in ("request", "get", "post", "put", "delete", "patch", "head", "options"):
            if hasattr(_req_api, _name):
                _fn = getattr(_req_api, _name)

                def _make_no_verify(fn):
                    def _wrapper(*a, **kw):
                        kw.setdefault("verify", False)
                        return fn(*a, **kw)
                    return _wrapper

                setattr(_req_api, _name, _make_no_verify(_fn))
                setattr(requests, _name, _make_no_verify(getattr(requests, _name)))

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    except Exception:
        pass

    # --- 3) httpx ---
    try:
        import httpx
        _orig_init = httpx.Client.__init__

        def _patched_init(self, *a, **kw):
            kw.setdefault("verify", False)
            _orig_init(self, *a, **kw)

        httpx.Client.__init__ = _patched_init
        _orig_ainit = httpx.AsyncClient.__init__

        def _patched_ainit(self, *a, **kw):
            kw.setdefault("verify", False)
            _orig_ainit(self, *a, **kw)

        httpx.AsyncClient.__init__ = _patched_ainit
    except Exception:
        pass


def _ensure_proxy_for_corporate_network() -> None:
    """确保子进程携带代理环境变量（数据下载需要）。

    代理地址从现有环境变量继承；若都没配则不设代理。
    """
    import os
    proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") \
            or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:
        proxy_val = proxy.strip()
        for key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
            os.environ[key] = proxy_val


def _ensure_local_no_proxy() -> None:
    """确保 localhost/回环请求不走代理。

    评测子进程常带 HTTP(S)_PROXY（数据下载需要），但被测模型 API
    通常在本地（如 mock-llm 127.0.0.1:8003）；若回环请求也被送进代理，
    会导致推理请求失败。
    合并（而非覆盖）已有 NO_PROXY，避免破坏用户手工配置的豁免列表。
    """
    import os
    merged = [h.strip() for h in (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").split(",") if h.strip()]
    for h in ("localhost", "127.0.0.1", "::1"):
        if h not in merged:
            merged.append(h)
    val = ",".join(merged)
    os.environ["NO_PROXY"] = val
    os.environ["no_proxy"] = val


def _prepare(tag: str) -> None:
    """预下载数据集到 evalscope 官方缓存（ModelScope / HF datasets 双轨）。

    三级策略递进：
      策略0  直接 modelscope.snapshot_download / MsDataset.load 拉数据到缓存
             —— 不经过 adapter 字段映射，最稳（网络通就行）
      策略1  adapter.load_dataset()（完整 evalscope 管线，字段校验）
             —— 与真实任务同一条加载路径，成功即任务可跑
      策略2  run_task 微型探测
             —— 最终兜底
    """
    import traceback as _tb

    # ---- 解析 bench mark meta ----
    dataset_id = None
    try:
        from evalscope.api.registry import BENCHMARK_REGISTRY
        meta = BENCHMARK_REGISTRY.get(tag)
        dataset_id = getattr(meta, "dataset_id", None) if meta else None
    except Exception:
        pass

    download_ok = False
    adapter_ok = False

    # =========================================================
    # 策略0：仅下载到缓存（不做字段映射/record_to_sample）
    # MsDataset.load 的 cache 复用机制会让后续 adapter.load_dataset
    # 直接走本地缓存，避免二次网络。
    # 尝试多个常见 split，因为 evalscope meta 里 eval_split 声明可能
    # 和 ModelScope 上实际 split 名（train / test / validation）不完全一致。
    # =========================================================
    if dataset_id:
        for split in ("train", "test", "validation"):
            try:
                print(f"[prepare:0] {tag} MsDataset.load({dataset_id!r}, split={split!r}) ...", flush=True)
                from modelscope import MsDataset
                ds = MsDataset.load(dataset_name=dataset_id, split=split)
                print(f"[prepare:0] MsDataset.load OK (split={split!r}), 类型={type(ds).__name__}", flush=True)
                download_ok = True
                break
            except Exception as exc:
                print(f"[prepare:0] split={split!r} 失败: {exc}", flush=True)
                _tb.print_exc()

    # =========================================================
    # 策略1：完整 adapter.load_dataset()（含字段校验）
    # 即使策略0 成功（缓存已就绪），我们仍尝试 adapter 验证，
    # 以便尽早发现字段名不匹配等问题；失败不影响 prepare 整体返回成功
    # （数据已在缓存，真实任务跑不起来时再处理）。
    # =========================================================
    try:
        from evalscope.api.registry import get_benchmark
        from evalscope.config import TaskConfig
        print(f"[prepare:1] {tag} adapter.load_dataset() ...", flush=True)
        cfg = TaskConfig(
            model="prepare",
            api_url="http://127.0.0.1:9/v1",
            api_key="EMPTY",
            eval_type="openai_api",
            datasets=[tag],
            limit=1,
            work_dir=str(Path(tempfile.mkdtemp(prefix="evalscope_prepare_"))),
            no_timestamp=True,
        )
        adapter = get_benchmark(tag, cfg)
        dataset = adapter.load_dataset()
        try:
            total = sum(len(v) for v in dataset.values()) if dataset else 0
            print(f"[prepare:1] adapter.load_dataset() OK: {total} 条样本", flush=True)
        except Exception:
            print(f"[prepare:1] adapter.load_dataset() OK", flush=True)
        adapter_ok = True
        download_ok = True
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[prepare:1] adapter.load_dataset() 失败: {exc}", flush=True)
        _tb.print_exc()

    if download_ok:
        print(f"[prepare] {tag} 数据已就绪" + ("（adapter 校验失败，真实任务运行时可能再报错）" if not adapter_ok else ""), flush=True)
        return

    # =========================================================
    # 策略2：run_task 微型探测（最终兜底）
    # 注意：ignore_errors 只在推理/评测阶段捕获，数据集加载阶段失败会直接抛，
    # 所以这条仅对「数据已下载到本地、推理端点不可达」这种情况有意义。
    # =========================================================
    print(f"[prepare:2] {tag} 进入 run_task 兜底 ...", flush=True)
    probe_dir = Path(tempfile.mkdtemp(prefix="evalscope_probe_"))
    from evalscope import run_task
    run_task({
        "model": "probe",
        "api_url": "http://127.0.0.1:9/v1",
        "api_key": "EMPTY",
        "eval_type": "openai_api",
        "datasets": [tag],
        "limit": 1,
        "eval_batch_size": 1,
        "work_dir": str(probe_dir),
        "no_timestamp": True,
        "ignore_errors": True,
        "enable_progress_tracker": False,
        "generation_config": {"retries": 1, "timeout": 5},
    })
    print(f"[prepare:2] run_task done for {tag}", flush=True)


def _patch_openai_sdk_for_corporate_network() -> None:
    """run 模式：强制禁用系统级代理 + 禁用 SSL 校验 + 禁用 keep-alive。

    代理劫持和 SSL 校验问题用 trust_env=False / verify=False 解决。
    keep-alive 连接在大量请求后会变 stale（325 次请求后第 326 次挂死），
    设 max_keepalive_connections=0 强制每次请求新建连接，开销可忽略（localhost）。
    """
    try:
        import httpx
    except ImportError:
        return

    _orig_client_init = httpx.Client.__init__
    _orig_async_init = httpx.AsyncClient.__init__

    def _patches_common(kwargs: dict) -> None:
        if 'trust_env' not in kwargs:
            kwargs['trust_env'] = False
        if 'verify' not in kwargs:
            kwargs['verify'] = False

    def _patched_client_init(self, *args, **kwargs):
        _patches_common(kwargs)
        _orig_client_init(self, *args, **kwargs)

    def _patched_async_init(self, *args, **kwargs):
        _patches_common(kwargs)
        _orig_async_init(self, *args, **kwargs)

    httpx.Client.__init__ = _patched_client_init
    httpx.AsyncClient.__init__ = _patched_async_init


def _probe_inference(api_url: str, api_key: str) -> None:
    """发一条真实的 POST /v1/chat/completions，确保推理通路真通。"""
    import requests as _r
    endpoint = api_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": "probe",
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": False,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    print(f"[run:probe] POST {endpoint} ...", flush=True)
    # trust_env=False 关键——绝不能让代理劫持 localhost 请求
    try:
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        session = _r.Session()
        # session 不走环境变量代理，也不做 SSL 校验
        session.trust_env = False
        resp = session.post(endpoint, json=payload, headers=headers, timeout=10, verify=False)
        if resp.status_code >= 400:
            print(f"[run:probe] HTTP {resp.status_code}: {resp.text[:300]}", flush=True)
            sys.exit(3)
        content = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
        print(f"[run:probe] OK (HTTP {resp.status_code}) reply={content[:60]!r}", flush=True)
    except Exception as exc:
        print(f"[run:probe] 失败: {exc}", flush=True)
        sys.exit(3)


def _run(cfg_path: str) -> None:
    """执行任务配置：models 列表逐模型 run_task，共享公共配置与 work_dir。"""
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    models = cfg.pop("models", [])
    if not models:
        print("[run] 配置缺少 models", flush=True)
        sys.exit(2)

    from evalscope import run_task
    failed: list[str] = []
    for m in models:
        task_cfg = {**cfg, **m}
        # 推理探针：确保 POST /v1/chat/completions 通路真通，再拉起 evalscope
        _probe_inference(cfg.get("api_url") or m.get("api_url") or "", cfg.get("api_key") or m.get("api_key") or "")
        try:
            print(f"[run] >>> 开始评测模型: {m.get('model')}", flush=True)
            run_task(task_cfg)
            print(f"[run] <<< 模型完成: {m.get('model')}", flush=True)
        except SystemExit as exc:
            # evalscope 校验失败（如未知 benchmark 标签）直接透传退出码
            print(f"[run] <<< 模型 {m.get('model')} 被拒绝: exit={exc.code}", flush=True)
            raise
        except Exception as exc:
            print(f"[run] <<< 模型 {m.get('model')} 评测异常: {exc}", flush=True)
            failed.append(str(m.get("model")))
    if failed:
        print(f"[run] 存在失败模型: {failed}", flush=True)
        sys.exit(1)


def _patch_fileio() -> None:
    """修复 erqa VLM 评测在 Windows 上崩溃的问题。

    根因：messages_to_markdown 对 base64 data URI 调用 os.path.isfile()，
    Windows 对超长路径（base64 字符串几千字符）的 os.stat() 触发断点异常
    (0x80000003) 导致 worker 线程崩溃，进而引发主线程 open() 永久挂死。
    """
    # 1. 对 data: URI 跳过 os.path.isfile，避免 Windows 断点异常
    _orig_isfile = os.path.isfile

    def _safe_isfile(path):
        if isinstance(path, str) and path.startswith('data:'):
            return False
        return _orig_isfile(path)

    os.path.isfile = _safe_isfile


def main() -> None:
    args = sys.argv[1:]
    if len(args) < 2:
        print("用法: task_entry.py --prepare <tag> | --run <config.json>", flush=True)
        sys.exit(2)
    mode = args[0]
    target = args[1]

    # 按需启用代理：
    #   --prepare  数据下载需要代理出口，同时放宽 SSL 自签名校验
    #   --run      推理端点通常在 localhost，不需要走代理；设了反而会把请求送进代理卡死
    if mode == "--prepare":
        _ensure_proxy_for_corporate_network()
        _relax_ssl_for_corporate_network()
    else:
        # run 模式：确保不继承任何代理环境变量（防止引擎进程/父进程带进来）
        for _k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
            os.environ.pop(_k, None)
        # 关键！OpenAI SDK 默认 httpx 读系统级代理 + 正常 SSL 校验
        # → 这里注入禁用代理 + 禁用 SSL 的 httpx client，让推理请求直连 localhost
        _patch_openai_sdk_for_corporate_network()
        _patch_fileio()

    # SSL 放宽是全局的（eval_type=openai_api 虽然走本地 mock-llm，但 httpx 校验自己证书也可能出问题）
    if mode != "--prepare":
        _relax_ssl_for_corporate_network()

    if mode == "--prepare":
        _prepare(target)
    elif mode == "--run":
        _run(target)
    else:
        print("用法: task_entry.py --prepare <tag> | --run <config.json>", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
