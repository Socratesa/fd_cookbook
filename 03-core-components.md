# V1 PD 分离核心组件详解

本文档详细分析 V1 PD 分离架构中的核心类和组件。

---

## 1. 组件总览

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Router 层                                       │
│  ┌─────────────┐    ┌─────────────────┐    ┌───────────────────────────┐   │
│  │ RouterArgs  │    │ InstanceInfo    │    │ Router                    │   │
│  │ (配置参数)   │    │ (实例信息)       │    │ (请求分发与实例管理)        │   │
│  └─────────────┘    └─────────────────┘    └───────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ HTTP + disaggregate_info
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           P/D Instance 层                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                          EngineService                               │   │
│  │  ┌──────────────┐  ┌───────────────────┐  ┌────────────────────┐   │   │
│  │  │ Scheduler    │  │ ResourceManagerV1 │  │ SplitwiseConnector │   │   │
│  │  │ (请求队列)    │  │ (资源管理)         │  │ (PD 通信)           │   │   │
│  │  └──────────────┘  └───────────────────┘  └────────────────────┘   │   │
│  │                                                                      │   │
│  │  ┌──────────────────┐  ┌─────────────────────────────────────────┐   │   │
│  │  │ TokenProcessor   │  │ EngineWorkerQueue                       │   │   │
│  │  │ (token 后处理)    │  │ (Engine-Worker 通信队列)                 │   │   │
│  │  └──────────────────┘  └─────────────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     Worker 进程                                      │   │
│  │  ┌──────────────────────┐    ┌─────────────────────────────────┐   │   │
│  │  │ PaddleDisWorkerProc  │    │ GpuWorker / ModelRunner         │   │   │
│  │  │ (Worker 进程包装)     │    │ (模型推理执行)                    │   │   │
│  │  └──────────────────────┘    └─────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                   Cache Manager 进程                                 │   │
│  │  ┌───────────────────────────────────────────────────────────────┐   │   │
│  │  │ CacheTransferManager (KV Cache 传输管理)                       │   │   │
│  │  └───────────────────────────────────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Router 层组件

### 2.1 Router 类

**文件位置**：[router/router.py#L68-L246](../fastdeploy/router/router.py#L68-L246)

**职责**：
- 接收和分发客户端请求
- 管理 Prefill/Decode 实例注册
- 选择 P/D 实例对
- 构建 `disaggregate_info`
- 健康检查

**核心属性**：

```python
class Router:
    def __init__(self, args):
        self.args = args
        self.host = args.host
        self.port = args.port
        self.splitwise = args.splitwise          # 是否启用 splitwise 模式
        self.timeout = args.request_timeout_secs # 请求超时
        
        # 实例列表
        self.mixed_servers = []                  # mixed 模式实例
        self.prefill_servers = []                # prefill 实例
        self.decode_servers = []                 # decode 实例
        self.lock = asyncio.Lock()               # 异步锁，保护实例列表
```

**核心方法**：

| 方法 | 说明 |
|------|------|
| `register_instance()` | 注册 P/D 实例 |
| `select_pd()` | 选择一对 P/D 实例 |
| `handle_splitwise_request()` | 处理 splitwise 请求 |
| `monitor_instance_health()` | 健康检查循环 |

### 2.2 InstanceInfo 类

**文件位置**：[router/utils.py#L32-L86](../fastdeploy/router/utils.py#L32-L86)

**职责**：封装实例注册信息

```python
@dataclass
class InstanceInfo:
    role: Union[InstanceRole, str]          # 角色：PREFILL/DECODE/MIXED
    host_ip: str                            # 实例 IP
    port: Union[int, str]                   # API Server 端口
    connector_port: Union[int, str] = 0     # ZMQ 通信端口
    engine_worker_queue_port: Union[int, str] = 0  # Engine-Worker 队列端口
    transfer_protocol: List[str] = field(default_factory=list)  # 传输协议
    rdma_ports: Union[List[str], List[int]] = field(default_factory=list)  # RDMA 端口
    device_ids: Union[List[str], List[int]] = field(default_factory=list)  # GPU 设备 ID
    tp_size: int = 1                        # 张量并行大小
```

### 2.3 InstanceRole 枚举

**文件位置**：[router/utils.py#L25-L28](../fastdeploy/router/utils.py#L25-L28)

```python
class InstanceRole(Enum):
    MIXED = 0    # 混合模式（同时处理 prefill 和 decode）
    PREFILL = 1  # 仅处理 prefill
    DECODE = 2   # 仅处理 decode
```

---

## 3. EngineService（引擎服务）

### 3.1 概述

**文件位置**：[engine/common_engine.py#L63-L1900](../fastdeploy/engine/common_engine.py#L63-L1900)

`EngineService` 是 P/D 实例的核心引擎，负责：
- 管理请求调度
- 协调 Worker 进程
- 处理 PD 分离通信
- 管理 KV Cache 资源

### 3.2 初始化

**文件位置**：[common_engine.py#L63-L150](../fastdeploy/engine/common_engine.py#L63-L150)

```python
class EngineService:
    def __init__(self, cfg, start_queue=True, use_async_llm=False):
        self.cfg = cfg
        self.use_async_llm = use_async_llm
        
        # 初始化调度器
        self.scheduler = cfg.scheduler_config.scheduler()
        
        # 初始化资源管理器（V1 版本）
        if envs.ENABLE_V1_KVCACHE_SCHEDULER:
            self.resource_manager = ResourceManagerV1(
                cfg.scheduler_config.max_num_seqs,
                cfg,
                cfg.parallel_config.tensor_parallel_size,
                cfg.scheduler_config.splitwise_role,
                cfg.parallel_config.local_data_parallel_id,
            )
        
        # 初始化 Engine-Worker 通信队列
        self.start_worker_queue_service(start_queue)
        
        # 初始化 SplitwiseConnector（PD 通信）
        self.split_connector = SplitwiseConnector(
            cfg, 
            self.engine_worker_queue, 
            self.resource_manager
        )
        
        # 初始化 TokenProcessor（token 后处理）
        self.token_processor = TokenProcessor(
            cfg=cfg,
            cached_generated_tokens=self.scheduler,
            engine_worker_queue=self.engine_worker_queue,
            split_connector=self.split_connector,
        )
```

### 3.3 启动流程

**文件位置**：[common_engine.py#L152-L177](../fastdeploy/engine/common_engine.py#L152-L177)

```python
def start(self, async_llm_pid=None):
    self.running = True
    
    # 1. 启动 Worker 服务（如果使用 AsyncLLM）
    if self.use_async_llm:
        self.start_worker_service(async_llm_pid)
    
    # 2. 启动调度线程（V1 版本）
    if envs.ENABLE_V1_KVCACHE_SCHEDULER:
        self.insert_task_to_worker_thread = threading.Thread(
            target=self._schedule_request_to_worker_v1, 
            daemon=True
        )
    self.insert_task_to_worker_thread.start()
    
    # 3. 启动 TokenProcessor
    self.token_processor.run()
    
    # 4. Decode 角色：启动 splitwise 请求处理线程
    if self.cfg.scheduler_config.splitwise_role == "decode":
        self._decode_process_splitwise_requests()
    
    # 5. 向 Router 注册
    self._register_to_router()
```

### 3.4 调度循环（V1）

**文件位置**：[common_engine.py#L750-L922](../fastdeploy/engine/common_engine.py#L750-L922)

这是 V1 版本的核心调度逻辑，根据角色（prefill/decode/mixed）执行不同的调度策略：

```python
def _schedule_request_to_worker_v1(self):
    """V1 调度循环（独立线程运行）"""
    
    def _fetch_request():
        # 从调度器获取待处理请求
        tasks = self.scheduler.get_requests(...)
        
        if self.cfg.scheduler_config.splitwise_role == "prefill":
            for task in tasks:
                # Prefill 端处理流程：
                # 1. 预分配 KV Cache 资源
                while not self.resource_manager.preallocate_resource_in_p(task):
                    time.sleep(0.005)
                
                # 2. 发送任务到 Decode，请求分配资源
                self.split_connector.send_splitwise_tasks([task], task.idx)
                
                # 3. 等待 Decode 确认
                status, msg = self.split_connector.check_decode_allocated(task)
            
            # 4. 发送 Cache 信息到 Cache Messager
            self.split_connector.send_cache_info_to_messager(tasks, 0)
            
            # 5. 添加到运行队列
            self.resource_manager.add_request_in_p(tasks)
    
    # 主调度循环
    while self.running:
        # 检查是否有待处理任务
        if self.engine_worker_queue.exist_tasks():
            time.sleep(0.001)
            continue
        
        # 异步获取请求
        get_request_pool.submit(_fetch_request)
        
        # 调度请求
        tasks, error_tasks = self.resource_manager.schedule()
        
        # 发送到 Worker
        if tasks:
            self.engine_worker_queue.put_tasks((tasks, self.resource_manager.real_bsz))
```

---

## 4. SplitwiseConnector（PD 通信器）

### 4.1 概述

**文件位置**：[splitwise/splitwise_connector.py#L31-L380](../fastdeploy/splitwise/splitwise_connector.py#L31-L380)

`SplitwiseConnector` 负责 Prefill 和 Decode 实例之间的通信。

### 4.2 初始化

**文件位置**：[splitwise_connector.py#L31-L66](../fastdeploy/splitwise/splitwise_connector.py#L31-L66)

```python
class SplitwiseConnector:
    def __init__(self, cfg, worker_queue, resource_manager):
        self.cfg = cfg
        self.engine_worker_queue = worker_queue
        self.resource_manager = resource_manager
        self.current_request_ids = dict()  # 追踪请求状态
        
        # 非 mixed 模式下初始化 ZMQ 网络
        if self.cfg.scheduler_config.splitwise_role != "mixed":
            self.zmq_ctx = zmq.Context()
            self.push_sockets: Dict[str, zmq.Socket] = {}
            self.io_executor = ThreadPoolExecutor(max_workers=4)
            self._init_network()
```

### 4.3 网络初始化

**文件位置**：[splitwise_connector.py#L68-L84](../fastdeploy/splitwise/splitwise_connector.py#L68-L84)

```python
def _init_network(self):
    """初始化 ZMQ 网络"""
    # 创建 ROUTER socket 用于接收消息
    self.router_socket = self.zmq_ctx.socket(zmq.ROUTER)
    self.router_socket.setsockopt(zmq.LINGER, 0)
    self.router_socket.setsockopt(zmq.SNDHWM, 1000)
    self.router_socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
    
    # 绑定到 PD 通信端口
    self.router_socket.bind(f"tcp://*:{self.cfg.cache_config.local_pd_comm_port}")
    
    # 设置 Poller 用于非阻塞接收
    self.poller = zmq.Poller()
    self.poller.register(self.router_socket, zmq.POLLIN)
```

### 4.4 消息接收循环

**文件位置**：[splitwise_connector.py#L86-L104](../fastdeploy/splitwise/splitwise_connector.py#L86-L104)

```python
def start_receiver(self):
    """消息接收线程（持续运行）"""
    while True:
        try:
            # 使用 Poller 非阻塞检查消息
            socks = dict(self.poller.poll(100))  # 100ms 超时
            if not socks:
                continue
            
            # 接收消息帧
            frames = self.router_socket.recv_multipart()
            
            # 异步处理消息
            self.io_executor.submit(self._process_message, frames)
            time.sleep(0.001)
        except Exception as e:
            self.logger.error(f"Receiver error: {e}")
            time.sleep(1)
```

### 4.5 核心方法

| 方法 | 调用方 | 说明 |
|------|--------|------|
| `send_splitwise_tasks()` | Prefill | 发送任务到 Decode 请求资源分配 |
| `check_decode_allocated()` | Prefill | 等待 Decode 确认资源分配 |
| `send_cache_info_to_messager()` | Prefill | 发送 KV Cache 信息到 Cache Manager |
| `send_cache_info_to_prefill()` | Decode | 发送资源分配结果到 Prefill |
| `send_first_token()` | Prefill | 发送第一个 token 到 Decode |

---

## 5. ResourceManagerV1（资源管理器）

### 5.1 概述

**文件位置**：[engine/sched/resource_manager_v1.py#L149-L1282](../fastdeploy/engine/sched/resource_manager_v1.py#L149-L1282)

`ResourceManagerV1` 是 V1 版本的资源管理器，负责：
- 管理 KV Cache blocks
- 调度 prefill/decode/preempted 任务
- 处理 PD 分离场景下的资源预分配

### 5.2 核心属性

**文件位置**：[resource_manager_v1.py#L158-L175](../fastdeploy/engine/sched/resource_manager_v1.py#L158-L175)

```python
class ResourceManagerV1(ResourceManager):
    def __init__(self, max_num_seqs, config, tensor_parallel_size, splitwise_role, local_data_parallel_id=0):
        super().__init__(...)
        self.config = config
        
        # 请求队列
        self.requests: dict[str, Request] = {}      # 所有请求
        self.waiting: deque[Request] = deque()      # 等待队列
        self.running: list[Request] = []            # 运行队列
        self.preallocated_reqs: dict[str, Request] = {}  # 预分配请求（PD 分离用）
        
        # 抢占调度支持
        self.to_be_rescheduled_request_id_set = set()
        
        # 锁
        self.lock = threading.Lock()
```

### 5.3 PD 分离相关方法

| 方法 | 调用方 | 说明 |
|------|--------|------|
| `preallocate_resource_in_p()` | Prefill | 在 Prefill 端预分配 KV Cache |
| `preallocate_resource_in_d()` | Decode | 在 Decode 端预分配 KV Cache |
| `add_request_in_p()` | Prefill | 添加请求到 Prefill 运行队列 |
| `add_prefilled_request()` | Decode | 添加已 prefill 的请求到 Decode |

---

## 6. TokenProcessor（Token 处理器）

### 6.1 概述

**文件位置**：[output/token_processor.py#L56-L1050](../fastdeploy/output/token_processor.py#L56-L1050)

`TokenProcessor` 负责：
- 从 Worker 获取生成的 tokens
- 处理采样结果
- 管理请求生命周期
- 发送响应

### 6.2 核心属性

**文件位置**：[token_processor.py#L56-L115](../fastdeploy/output/token_processor.py#L56-L115)

```python
class TokenProcessor:
    def __init__(self, cfg, cached_generated_tokens, engine_worker_queue, split_connector):
        self.cfg = cfg
        self.cached_generated_tokens = cached_generated_tokens  # 调度器引用
        self.resource_manager = None
        self.engine_worker_queue = engine_worker_queue
        self.tokens_counter = Counter()  # 每个请求的 token 计数
        self.split_connector = split_connector  # PD 通信器引用
```

### 6.3 运行方式

**文件位置**：[token_processor.py#L165-L175](../fastdeploy/output/token_processor.py#L165-L175)

```python
def run(self):
    """启动 token 处理线程"""
    assert self.resource_manager is not None
    
    if envs.FD_USE_GET_SAVE_OUTPUT_V1:
        # 使用 ZMQ 接收输出
        self.worker = threading.Thread(target=self.process_sampling_results_use_zmq)
    else:
        self.worker = threading.Thread(target=self.process_sampling_results)
    
    self.worker.daemon = True
    self.worker.start()
```

---

## 7. EngineWorkerQueue（Engine-Worker 通信队列）

### 7.1 概述

**文件位置**：[inter_communicator/engine_worker_queue.py#L34-L847](../fastdeploy/inter_communicator/engine_worker_queue.py#L34-L847)

`EngineWorkerQueue` 是 Engine 进程和 Worker 进程之间的通信桥梁，基于 Python multiprocessing Manager 实现跨进程共享。

### 7.2 核心属性

**文件位置**：[engine_worker_queue.py#L74-L100](../fastdeploy/inter_communicator/engine_worker_queue.py#L74-L100)

```python
class EngineWorkerQueue:
    def __init__(self, address, authkey, is_server, num_client, ...):
        if is_server:
            # 服务端共享资源
            self.tasks_init: List[List[Any]] = [list() for _ in range(local_data_parallel_size)]
            self.cache_infos_init: List[List[Any]] = [list() for _ in range(local_data_parallel_size)]
            self.connect_rdma_tasks_list = [list() for _ in range(local_data_parallel_size)]
```

### 7.3 核心方法

| 方法 | 说明 |
|------|------|
| `put_tasks()` | Engine 发送任务到 Worker |
| `get_tasks()` | Worker 获取任务 |
| `put_cache_info()` | 发送 KV Cache 信息 |
| `put_disaggregated_tasks()` | 发送 PD 分离任务 |
| `get_disaggregated_tasks()` | 获取 PD 分离任务 |

---

## 8. Worker 相关组件

### 8.1 PaddleDisWorkerProc

**文件位置**：[worker/worker_process.py#L140-L200](../fastdeploy/worker/worker_process.py#L140-L200)

**职责**：Worker 进程的主包装类，负责：
- 初始化设备
- 管理任务队列
- 执行事件循环

```python
class PaddleDisWorkerProc:
    def __init__(self, fd_config, ranks=1, local_rank=0):
        self.ranks = ranks
        self.local_rank = local_rank
        self.fd_config = fd_config
        
        # 获取具体的 Worker 实现
        self.worker = get_worker(fd_config=fd_config, local_rank=local_rank, rank=ranks)
```

### 8.2 事件循环

**文件位置**：[worker_process.py#L405-L518](../fastdeploy/worker/worker_process.py#L405-L518)

```python
def event_loop_normal(self) -> None:
    """Worker 主事件循环"""
    while True:
        # 1. 检测任务队列
        if self.exist_task_signal.value[0] == ExistTaskStatus.EXIST:
            tasks, read_finish = self.task_queue.get_tasks()
            
            req_dicts = []
            for req_dict, bsz in tasks:
                max_occupied_batch_index = int(bsz)
                req_dicts.extend(req_dict)
            
            # 2. 预处理 prefill 输入
            self.worker.preprocess_new_task(req_dicts, max_occupied_batch_index)
        
        # 3. 执行模型推理
        self.worker.execute_model(req_dicts, max_occupied_batch_index)
        
        # 4. 更新 prefill 状态信号
        self.exist_prefill_task_signal.value[0] = self.worker.exist_prefill()
```

### 8.3 GpuWorker

**文件位置**：`fastdeploy/worker/gpu_worker.py`

**职责**：GPU 设备上的具体 Worker 实现

```python
class GpuWorker(WorkerBase):
    def init_device(self):
        self.device_ids = self.parallel_config.device_ids.split(",")
        paddle.device.set_device(f"gpu:{self.local_rank}")
        
        # 创建 ModelRunner
        self.model_runner = ModelRunner(
            fd_config=self.fd_config,
            device=self.device,
            device_id=int(self.device_ids[self.local_rank]),
            rank=self.rank,
            local_rank=self.local_rank,
        )
    
    def execute_model(self, model_forward_batch, num_running_request):
        return self.model_runner.execute_model(model_forward_batch, num_running_request)
```

---

## 9. AsyncLLM（异步 LLM 引擎）

### 9.1 概述

**文件位置**：[engine/async_llm.py#L245-L620](../fastdeploy/engine/async_llm.py#L245-L620)

`AsyncLLM` 是面向 API Server 的高层接口，封装了 `EngineService` 的生命周期管理。

### 9.2 架构关系

```
┌─────────────────────────────────────────────────────────┐
│                     API Server 进程                      │
│  ┌──────────────────────────────────────────────────┐  │
│  │                    AsyncLLM                       │  │
│  │  ┌────────────────────────────────────────────┐  │  │
│  │  │           EngineServiceClient              │  │  │
│  │  │  (管理 EngineService 进程生命周期)           │  │  │
│  │  └────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────┘  │
│                          │                              │
│                          │ 启动子进程                    │
│                          ▼                              │
│  ┌──────────────────────────────────────────────────┐  │
│  │              EngineService 进程                   │  │
│  │  (调度、资源管理、Worker 管理、PD 通信)            │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### 9.3 启动 EngineService 进程

**文件位置**：[async_llm.py#L130-L165](../fastdeploy/engine/async_llm.py#L130-L165)

```python
def _start_engine_process(self):
    def run_engine():
        # 创建 EngineService 实例
        engine = EngineService(self.cfg, use_async_llm=True)
        
        # 启动引擎（包括 ZMQ 服务）
        engine.start(async_llm_pid=self.engine_pid)
        
        # 保持运行直到收到关闭信号
        while self.shutdown_signal.value == 0 and engine.running:
            time.sleep(0.5)
    
    # 在独立进程中启动
    self.engine_process = multiprocessing.Process(target=run_engine)
    self.engine_process.start()
```

---

## 10. 组件关系总结

```
                              ┌─────────────┐
                              │   Client    │
                              └──────┬──────┘
                                     │
                              ┌──────▼──────┐
                              │   Router    │
                              └──────┬──────┘
                                     │
          ┌──────────────────────────┼──────────────────────────┐
          │                          │                          │
   ┌──────▼──────┐            ┌──────▼──────┐            ┌──────▼──────┐
   │  Prefill    │◄──ZMQ────►│   Decode    │◄──ZMQ────►│   Decode    │
   │  Instance   │            │  Instance   │            │  Instance   │
   └──────┬──────┘            └──────┬──────┘            └─────────────┘
          │                          │
   ┌──────▼──────────────────────────▼──────┐
   │            EngineService               │
   │  ┌────────────┐  ┌─────────────────┐  │
   │  │ Scheduler  │  │ ResourceManager │  │
   │  └────────────┘  └─────────────────┘  │
   │  ┌─────────────────────────────────┐  │
   │  │      SplitwiseConnector         │  │
   │  └─────────────────────────────────┘  │
   │  ┌─────────────────────────────────┐  │
   │  │      EngineWorkerQueue          │  │
   │  └──────────────┬──────────────────┘  │
   └─────────────────┼─────────────────────┘
                     │
              ┌──────▼──────┐
              │   Worker    │
              │   进程       │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │ ModelRunner │
              │  (模型推理)  │
              └─────────────┘
```
