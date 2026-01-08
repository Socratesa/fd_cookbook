# V1 PD 分离进程与线程模型

本文档详细分析 Prefill 和 Decode 实例的进程/线程架构，包括创建时机、各自职责以及协作方式。

---

## 1. 进程/线程总览

### 1.1 Prefill 实例进程模型

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           Prefill Instance                                       │
│                                                                                  │
│  ┌────────────────────────────────────────────────────────────────────────────┐ │
│  │                        API Server 主进程                                    │ │
│  │  ┌──────────────────────────────────────────────────────────────────────┐  │ │
│  │  │                         AsyncLLM                                      │  │ │
│  │  │  - HTTP 请求处理                                                       │  │ │
│  │  │  - ZMQ 客户端（与 EngineService 通信）                                   │  │ │
│  │  └──────────────────────────────────────────────────────────────────────┘  │ │
│  └────────────────────────────────────────────────────────────────────────────┘ │
│                                    │                                             │
│                                    │ multiprocessing.Process                    │
│                                    ▼                                             │
│  ┌────────────────────────────────────────────────────────────────────────────┐ │
│  │                      EngineService 子进程                                   │ │
│  │                                                                              │ │
│  │  线程列表:                                                                   │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [主线程] EngineService.start() + 事件循环                           │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [调度线程] _schedule_request_to_worker_v1()                        │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [Token处理线程] TokenProcessor.process_sampling_results_use_zmq() │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [ZMQ发送线程] _zmq_sender_thread()                                 │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [ZMQ接收线程] _recv_request_and_insert_scheduler()                 │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [PD通信线程] SplitwiseConnector.start_receiver()                   │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [注册线程] _register_to_router()                                   │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  └────────────────────────────────────────────────────────────────────────────┘ │
│                                    │                                             │
│                                    │ subprocess (paddle.distributed)            │
│                                    ▼                                             │
│  ┌────────────────────────────────────────────────────────────────────────────┐ │
│  │                       Worker 子进程 (× TP_SIZE)                            │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [主线程] event_loop_normal() - 推理事件循环                         │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  └────────────────────────────────────────────────────────────────────────────┘ │
│                                    │                                             │
│                                    │ subprocess                                  │
│                                    ▼                                             │
│  ┌────────────────────────────────────────────────────────────────────────────┐ │
│  │                   Cache Manager 子进程 (× TP_SIZE)                         │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [主线程] CacheTransferManager - KV Cache 传输                       │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  └────────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Decode 实例进程模型

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            Decode Instance                                       │
│                                                                                  │
│  ┌────────────────────────────────────────────────────────────────────────────┐ │
│  │                        API Server 主进程                                    │ │
│  │  （同 Prefill）                                                             │ │
│  └────────────────────────────────────────────────────────────────────────────┘ │
│                                    │                                             │
│                                    ▼                                             │
│  ┌────────────────────────────────────────────────────────────────────────────┐ │
│  │                      EngineService 子进程                                   │ │
│  │                                                                              │ │
│  │  线程列表 (包含 Prefill 所有线程，额外增加):                                    │ │
│  │  ┌────────────────────────────────────────────────────────────────────┐    │ │
│  │  │ [Decode处理线程] _decode_process_splitwise_requests()              │    │ │
│  │  │   - 接收 Prefill 发来的任务                                          │    │ │
│  │  │   - 资源预分配                                                       │    │ │
│  │  │   - 处理已 prefill 的请求                                            │    │ │
│  │  └────────────────────────────────────────────────────────────────────┘    │ │
│  └────────────────────────────────────────────────────────────────────────────┘ │
│                                    │                                             │
│                                    ▼                                             │
│  ┌────────────────────────────────────────────────────────────────────────────┐ │
│  │                       Worker 子进程 + Cache Manager 子进程                   │ │
│  │                           （同 Prefill）                                     │ │
│  └────────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 进程创建详解

### 2.1 API Server 主进程

**启动命令**：
```bash
python -m fastdeploy.entrypoints.openai.api_server \
    --model ${MODEL_NAME} \
    --port ${PORT} \
    --splitwise-role "prefill"  # 或 "decode"
```

**入口文件**：`fastdeploy/entrypoints/openai/api_server.py`

**职责**：
- 启动 FastAPI HTTP 服务
- 创建 AsyncLLM 实例
- 处理 HTTP 请求

### 2.2 EngineService 子进程

**创建时机**：AsyncLLM 初始化时

**文件位置**：[async_llm.py#L130-L165](../fastdeploy/engine/async_llm.py#L130-L165)

```python
def _start_engine_process(self):
    def run_engine():
        # 在子进程中创建 EngineService
        engine = EngineService(self.cfg, use_async_llm=True)
        
        # 启动引擎（启动所有内部线程和子进程）
        engine.start(async_llm_pid=self.engine_pid)
        
        # 保持运行
        while self.shutdown_signal.value == 0 and engine.running:
            time.sleep(0.5)
    
    # 使用 multiprocessing 创建子进程
    self.engine_process = multiprocessing.Process(target=run_engine)
    self.engine_process.start()
```

**职责**：
- 管理请求调度
- 协调 Worker 进程
- 处理 PD 通信
- 管理 KV Cache 资源

### 2.3 Worker 子进程

**创建时机**：EngineService.start_worker_service() 中

**文件位置**：[common_engine.py#L535-L600](../fastdeploy/engine/common_engine.py#L535-L600)

```python
def _start_worker_service(self):
    """启动 Worker 进程"""
    # 构建启动命令
    cmd = [
        "python", "-m", "fastdeploy.worker.worker_process",
        "--parallel_config", json.dumps(self.cfg.parallel_config.to_dict()),
        "--model_config", json.dumps(self.cfg.model_config.to_dict()),
        # ... 其他配置参数
    ]
    
    # 使用 subprocess 启动（支持 paddle.distributed）
    proc = subprocess.Popen(cmd, env=env)
    return proc
```

**进程数量**：`tensor_parallel_size` 个（TP 并行）

**职责**：
- 执行模型推理
- 管理 GPU 设备
- 处理 KV Cache 操作

### 2.4 Cache Manager 子进程

**创建时机**：EngineService.start_cache_service() 中

**文件位置**：[common_engine.py#L1350-L1360](../fastdeploy/engine/common_engine.py#L1350-L1360)

```python
def start_cache_service(self, device_ids, ipc_signal_suffix):
    console_logger.debug("Start cache manager...")
    return self.resource_manager.cache_manager.launch_cache_manager(
        cache_config=self.cfg.cache_config,
        tensor_parallel_size=self.cfg.parallel_config.tensor_parallel_size,
        device_ids=device_ids,
        pod_ip=self.cfg.master_ip,
        engine_worker_queue_port=self.cfg.parallel_config.local_engine_worker_queue_port,
        ipc_suffix=ipc_signal_suffix,
        create_cache_tensor=False,
    )
```

**进程数量**：`tensor_parallel_size` 个

**职责**：
- 管理 KV Cache 传输
- 处理 IPC/RDMA 数据传输
- 同步 Cache 状态

---

## 3. 线程创建详解

### 3.1 调度线程

**创建时机**：EngineService.start() 中

**文件位置**：[common_engine.py#L161-L168](../fastdeploy/engine/common_engine.py#L161-L168)

```python
def start(self, async_llm_pid=None):
    # ...
    if envs.ENABLE_V1_KVCACHE_SCHEDULER:
        self.insert_task_to_worker_thread = threading.Thread(
            target=self._schedule_request_to_worker_v1, 
            daemon=True
        )
    self.insert_task_to_worker_thread.start()
```

**职责**：
- 从调度器获取请求
- 分配资源
- 发送任务到 Worker
- **Prefill 特有**：发送 splitwise 任务到 Decode

### 3.2 Token 处理线程

**创建时机**：TokenProcessor.run() 中

**文件位置**：[token_processor.py#L165-L175](../fastdeploy/output/token_processor.py#L165-L175)

```python
def run(self):
    if envs.FD_USE_GET_SAVE_OUTPUT_V1:
        self.worker = threading.Thread(target=self.process_sampling_results_use_zmq)
    else:
        self.worker = threading.Thread(target=self.process_sampling_results)
    self.worker.daemon = True
    self.worker.start()
```

**职责**：
- 从 Worker 接收生成的 tokens
- 处理采样结果
- 更新请求状态
- 触发资源回收

### 3.3 ZMQ 发送线程

**创建时机**：EngineService.start_zmq_service() 中

**文件位置**：[common_engine.py#L1050-L1100](../fastdeploy/engine/common_engine.py#L1050-L1100)

```python
def start_zmq_service(self, async_llm_pid):
    """启动 ZMQ 服务用于与 AsyncLLM 通信"""
    # 发送线程
    self.send_response_thread = threading.Thread(
        target=self._zmq_sender_thread,
        daemon=True
    )
    self.send_response_thread.start()
```

**职责**：
- 将生成结果通过 ZMQ 发送给 AsyncLLM
- 处理响应队列

### 3.4 ZMQ 接收线程

**创建时机**：EngineService.start_zmq_service() 中

**文件位置**：[common_engine.py#L1100-L1150](../fastdeploy/engine/common_engine.py#L1100-L1150)

```python
def start_zmq_service(self, async_llm_pid):
    # 接收线程
    self.recv_request_thread = threading.Thread(
        target=self._recv_request_and_insert_scheduler,
        daemon=True
    )
    self.recv_request_thread.start()
```

**职责**：
- 接收 AsyncLLM 发来的请求
- 将请求插入调度器队列

### 3.5 PD 通信线程

**创建时机**：SplitwiseConnector 初始化后，由 EngineService 启动

**文件位置**：[splitwise_connector.py#L86-L104](../fastdeploy/splitwise/splitwise_connector.py#L86-L104)

```python
def start_receiver(self):
    """消息接收循环（在独立线程中运行）"""
    while True:
        try:
            socks = dict(self.poller.poll(100))
            if not socks:
                continue
            frames = self.router_socket.recv_multipart()
            self.io_executor.submit(self._process_message, frames)
            time.sleep(0.001)
        except Exception as e:
            self.logger.error(f"Receiver error: {e}")
            time.sleep(1)
```

**职责**：
- 接收来自其他实例的 ZMQ 消息
- 分发到消息处理器

### 3.6 Decode 处理线程（仅 Decode 实例）

**创建时机**：EngineService.start() 中，仅当 `splitwise_role == "decode"`

**文件位置**：[common_engine.py#L1224-L1347](../fastdeploy/engine/common_engine.py#L1224-L1347)

```python
def _decode_process_splitwise_requests(self):
    """Decode 专用线程"""
    
    def decode_loop():
        while self.running:
            try:
                _fetch_requests()                    # 获取请求
                _process_allocate_resource_requests()  # 处理资源分配
                _process_prefilled_requests()        # 处理已 prefill 请求
                time.sleep(0.001)
            except Exception as e:
                self.llm_logger.error(f"Error: {e}")
                time.sleep(0.01)
    
    threading.Thread(target=decode_loop, daemon=True).start()
```

**职责**：
- 接收 Prefill 发来的任务
- 预分配 KV Cache 资源
- 处理已 prefill 的请求，加入 decode 队列

### 3.7 注册线程

**创建时机**：EngineService.start() 后

**文件位置**：[common_engine.py#L1380-L1450](../fastdeploy/engine/common_engine.py#L1380-L1450)

```python
def _register_to_router(self):
    """定期向 Router 注册"""
    def _register():
        while True:
            try:
                # 发送注册信息到 Router
                response = requests.post(
                    f"{router_url}/register",
                    json=self.cfg.register_info,
                    timeout=timeout
                )
                if response.status_code == 200:
                    is_registered = True
            except Exception as e:
                self.llm_logger.error(f"Register failed: {e}")
            
            time.sleep(sleep_seconds)
    
    threading.Thread(target=_register, daemon=True).start()
```

**职责**：
- 定期向 Router 发送注册/心跳
- 保持实例在 Router 中的注册状态

---

## 4. Worker 进程事件循环

### 4.1 主循环结构

**文件位置**：[worker_process.py#L405-L518](../fastdeploy/worker/worker_process.py#L405-L518)

```python
def event_loop_normal(self) -> None:
    """Worker 主事件循环"""
    while True:
        # 1. 更新健康状态
        self.worker_healthy_live_signal.value[tp_rank % self.max_chips_per_node] = int(time.time())
        
        # 2. 检测任务队列（仅 tp_rank=0）
        if tp_rank == 0:
            if self.task_queue.exist_tasks():
                self.exist_task_signal.value[0] = ExistTaskStatus.EXIST
        
        # 3. 同步信号（多 TP 场景）
        self._tp_barrier_wait() if tp_size > 1 else None
        
        # 4. 获取任务
        if self.exist_task_signal.value[0] == ExistTaskStatus.EXIST:
            tasks, read_finish = self.task_queue.get_tasks()
            
            req_dicts = []
            for req_dict, bsz in tasks:
                max_occupied_batch_index = int(bsz)
                req_dicts.extend(req_dict)
            
            # 5. 预处理新任务
            self.worker.preprocess_new_task(req_dicts, max_occupied_batch_index)
        
        # 6. 执行模型推理
        self.worker.execute_model(req_dicts, max_occupied_batch_index)
        
        # 7. 更新 prefill 状态
        self.exist_prefill_task_signal.value[0] = self.worker.exist_prefill()
```

### 4.2 循环关键点

| 步骤 | 说明 |
|------|------|
| 健康状态更新 | 写入当前时间戳到共享内存，供 Engine 监控 |
| 任务检测 | 仅 tp_rank=0 检测，避免重复读取 |
| TP 同步 | 多 GPU 并行时需要同步 |
| 获取任务 | 从 EngineWorkerQueue 获取待处理请求 |
| 预处理 | 准备模型输入（token IDs、attention mask 等） |
| 模型推理 | 执行实际的 Transformer forward |
| 状态更新 | 通知 Engine 是否还有 prefill 任务 |

---

## 5. 进程/线程启动时序

### 5.1 Prefill 实例启动时序

```
时间线 ────────────────────────────────────────────────────────────────────────►

API Server 主进程启动
         │
         ▼
    AsyncLLM.__init__()
         │
         ├──────────────────────────────────────────────────────────────────┐
         │                                                                  │
         ▼                                                                  │
    EngineService 子进程启动 (multiprocessing)                               │
         │                                                                  │
         ▼                                                                  │
    EngineService.__init__()                                                │
         │                                                                  │
         ├── 创建 Scheduler                                                  │
         ├── 创建 ResourceManagerV1                                         │
         ├── 创建 EngineWorkerQueue                                         │
         ├── 创建 SplitwiseConnector                                        │
         └── 创建 TokenProcessor                                            │
         │                                                                  │
         ▼                                                                  │
    EngineService.start()                                                   │
         │                                                                  │
         ├── start_worker_service()                                         │
         │      │                                                           │
         │      ├── Worker 子进程启动 (subprocess) ──────────────────────┐   │
         │      │                                                        │   │
         │      └── Cache Manager 子进程启动 (subprocess) ──────────────┐│   │
         │                                                              ││   │
         ├── 启动调度线程 (_schedule_request_to_worker_v1)               ││   │
         │                                                              ││   │
         ├── 启动 Token 处理线程 (process_sampling_results_use_zmq)      ││   │
         │                                                              ││   │
         ├── 启动 PD 通信线程 (start_receiver)                           ││   │
         │                                                              ││   │
         ├── 启动 ZMQ 发送/接收线程                                       ││   │
         │                                                              ││   │
         └── 启动注册线程 (_register_to_router)                          ││   │
                                                                        ││   │
                                                              ┌─────────┘│   │
                                                              │          │   │
                                                              ▼          │   │
                                              Worker 进程: event_loop_normal()
                                                                         │   │
                                                              ┌──────────┘   │
                                                              │              │
                                                              ▼              │
                                              Cache Manager: 传输循环         │
                                                                             │
                                                                             │
                                              ◄───────────────────────────────┘
                                              主进程等待 Engine 就绪
```

### 5.2 Decode 实例额外启动

```
时间线 ────────────────────────────────────────────────────────────────────────►

（前面与 Prefill 相同）
         │
         ▼
    EngineService.start()
         │
         ├── （所有 Prefill 的线程）
         │
         └── 额外启动 Decode 处理线程 (_decode_process_splitwise_requests)
                   │
                   └── decode_loop() 持续运行
```

---

## 6. 进程/线程间通信

### 6.1 通信机制总结

| 通信对 | 机制 | 说明 |
|--------|------|------|
| AsyncLLM ↔ EngineService | ZMQ (IPC) | 请求提交与结果返回 |
| EngineService ↔ Worker | EngineWorkerQueue (Manager) | 任务分发与结果收集 |
| EngineService ↔ Cache Manager | EngineCacheQueue (Manager) | Cache 任务调度 |
| Prefill ↔ Decode | ZMQ (TCP) | PD 分离通信 |
| Worker ↔ Cache Manager | 共享内存 (IPC) | KV Cache 数据传输 |
| 进程间状态同步 | IPCSignal (共享内存) | 状态标志同步 |

### 6.2 IPCSignal 列表

| 信号名 | 用途 |
|--------|------|
| `exist_task_signal` | Worker 感知是否有新任务 |
| `exist_prefill_task_signal` | 感知是否有 prefill 任务 |
| `worker_healthy_live_signal` | Worker 健康状态时间戳 |
| `loaded_model_signal` | 模型是否加载完成 |
| `cache_ready_signal` | KV Cache 是否就绪 |
| `need_block_num_signal` | 请求所需 block 数量 |

### 6.3 通信流程示例

**Prefill → Decode 资源请求流程**：

```
Prefill EngineService                    Decode EngineService
(调度线程)                                (Decode处理线程)
    │                                         │
    │ 1. preallocate_resource_in_p()          │
    │                                         │
    │ 2. send_splitwise_tasks()               │
    │    ───ZMQ: "prefill" 消息────────────────►│
    │                                         │ 3. _handle_prefill()
    │                                         │    put_disaggregated_tasks()
    │                                         │
    │                                         │ 4. _process_allocate_resource_requests()
    │                                         │    preallocate_resource_in_d()
    │                                         │
    │◄───ZMQ: "cache_sync" 消息───────────────│ 5. send_cache_info_to_prefill()
    │                                         │
    │ 6. check_decode_allocated()             │
    │    (解除阻塞)                            │
    │                                         │
    │ 7. send_cache_info_to_messager()        │
    │    ───EngineWorkerQueue──────────────────►│
    │                                         │
```

---

## 7. 线程安全与同步

### 7.1 锁机制

| 锁 | 位置 | 保护对象 |
|-----|------|----------|
| `Router.lock` | router.py | prefill_servers, decode_servers 列表 |
| `ResourceManagerV1.lock` | resource_manager_v1.py | requests, waiting, running 队列 |
| `EngineWorkerQueue 内部锁` | engine_worker_queue.py | 共享任务队列 |

### 7.2 同步机制

| 机制 | 用途 |
|------|------|
| `threading.Barrier` | TP 并行时的 Worker 同步 |
| `asyncio.Lock` | Router 异步操作保护 |
| `IPCSignal` | 跨进程状态同步 |
| `zmq.Poller` | 非阻塞消息接收 |

---

## 8. 进程/线程生命周期

### 8.1 启动顺序

```
1. API Server 主进程
   └── 2. EngineService 子进程
         ├── 3. Worker 子进程 (× TP_SIZE)
         ├── 4. Cache Manager 子进程 (× TP_SIZE)
         └── 5. 各内部线程
```

### 8.2 关闭顺序

```
1. API Server 收到关闭信号
   └── 2. 通知 EngineService 关闭 (shutdown_signal)
         ├── 3. 停止各内部线程 (daemon=True 自动退出)
         ├── 4. 终止 Worker 子进程
         └── 5. 终止 Cache Manager 子进程
```
