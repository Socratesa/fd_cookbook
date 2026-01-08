# FastDeploy Worker 层次详解 (NVIDIA GPU)

本文档深入分析 FastDeploy 的 Worker 层架构，特别是 NVIDIA GPU Worker 的实现细节、多卡协作机制、以及完整的数据流程。

---

## 1. Worker 架构概览

### 1.1 整体层次结构

```
Engine
  │
  ├── EngineWorkerQueue (任务队列/IPC通信)
  │
  └── PaddleDisWorkerProc (分布式进程封装)
        │
        ├── IPCSignal (共享内存信号)
        │
        └── GpuWorker (设备抽象层)
              │
              └── GPUModelRunner (模型执行器)
                    │
                    ├── Model (模型实例)
                    ├── Sampler (采样器)
                    └── AttentionBackend (注意力后端)
```

### 1.2 核心文件清单

| 文件 | 核心类 | 职责 |
|------|--------|------|
| [fastdeploy/worker/worker_base.py](../fastdeploy/worker/worker_base.py) | `WorkerBase` | Worker 抽象基类，定义接口规范 |
| [fastdeploy/worker/gpu_worker.py](../fastdeploy/worker/gpu_worker.py) | `GpuWorker` | NVIDIA GPU 的 Worker 实现 |
| [fastdeploy/worker/worker_process.py](../fastdeploy/worker/worker_process.py) | `PaddleDisWorkerProc` | 分布式进程管理、事件循环 |
| [fastdeploy/worker/gpu_model_runner.py](../fastdeploy/worker/gpu_model_runner.py) | `GPUModelRunner` | GPU 模型执行逻辑 |

---

## 2. WorkerBase 抽象基类

`WorkerBase` 定义了 Worker 的标准接口，使框架可以为不同硬件提供不同实现。

```python
# fastdeploy/worker/worker_base.py

class WorkerBase(ABC):
    """
    Engine -> (WIP)Executor -> Worker -> ModelRunner -> Model
    Worker interface that allows inference framework to cleanly 
    separate implementations for different hardware.
    """
    def __init__(self, fd_config: FDConfig, local_rank: int, rank: int):
        self.fd_config = fd_config
        self.model_config = fd_config.model_config
        self.parallel_config = fd_config.parallel_config
        self.device_config = fd_config.device_config
        self.cache_config = fd_config.cache_config
        
        self.device: Optional[str]  # 设备标识 (如 "gpu:0")
        self.local_rank = local_rank  # 节点内 rank
        self.rank = rank  # 全局 rank
        self.model_runner: Optional[ModelRunnerBase]  # 模型执行器

    @abstractmethod
    def init_device(self) -> None:
        """初始化设备"""
        ...

    @abstractmethod
    def initialize_cache(self, num_gpu_blocks: int) -> None:
        """初始化 KV Cache"""
        ...

    @abstractmethod
    def load_model(self) -> None:
        """加载模型权重"""
        ...

    @abstractmethod
    def execute_model(self, model_forward_batch=None) -> Optional[ModelRunnerOutput]:
        """执行模型推理"""
        ...
```

---

## 3. GpuWorker 详解

### 3.1 设备初始化

```python
# fastdeploy/worker/gpu_worker.py

class GpuWorker(WorkerBase):
    def init_device(self):
        """Initialize device and construct model runner"""
        self.max_chips_per_node = 8  # 单节点最大 GPU 数
        
        # 1. 设置 CUDA 设备
        self.device_ids = self.parallel_config.device_ids.split(",")
        self.device = f"gpu:{self.local_rank % self.max_chips_per_node}"
        paddle.device.set_device(self.device)
        paddle.set_default_dtype(self.model_config.dtype)
        
        # 2. 清理显存
        gc.collect()
        paddle.device.cuda.empty_cache()
        
        # 3. 启用自定义 AllReduce (TP > 1 时)
        if (not self.parallel_config.disable_custom_all_reduce
            and self.parallel_config.tensor_parallel_size > 1
            and paddle.is_compiled_with_cuda()):
            from fastdeploy.distributed.communication import use_custom_allreduce
            use_custom_allreduce()  # 使用 IPC 共享内存加速
        
        # 4. 设置随机种子
        set_random_seed(self.fd_config.model_config.seed)
        
        # 5. 构建 ModelRunner
        self.model_runner: ModelRunnerBase = ModelRunner(
            fd_config=self.fd_config,
            device=self.device,
            device_id=int(self.device_ids[self.local_rank % self.max_chips_per_node]),
            rank=self.rank,
            local_rank=self.local_rank,
        )
```

### 3.2 内存 Profiling

```python
def determine_available_memory(self) -> int:
    """
    Profiles the peak memory usage of the model to determine how much
    memory can be used for KV cache without OOMs.
    """
    # 1. 记录 Profile 前的内存状态
    paddle.device.cuda.reset_max_memory_reserved(local_rank)
    paddle_reserved_mem_before_run = paddle.device.cuda.max_memory_reserved(local_rank)
    
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
    before_run_meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
    
    # 2. 执行 Profile Run (dummy forward)
    self.model_runner.profile_run()
    
    # 3. 计算可用 KV Cache 内存
    after_run_meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
    
    available_kv_cache_memory = (
        after_run_meminfo.total * self.cache_config.gpu_memory_utilization
        - after_run_meminfo.used
        - paddle_peak_increase
    )
    
    return available_kv_cache_memory
```

### 3.3 模型执行

```python
def execute_model(
    self,
    model_forward_batch: Optional[List[Request]] = None,
    num_running_request: int = None,
) -> Optional[ModelRunnerOutput]:
    """执行模型推理"""
    output = self.model_runner.execute_model(model_forward_batch, num_running_request)
    return output
```

---

## 4. PaddleDisWorkerProc 详解

`PaddleDisWorkerProc` 是 Worker 进程的核心封装，负责分布式协调和事件循环。

### 4.1 Worker 工厂函数

```python
# fastdeploy/worker/worker_process.py

def get_worker(fd_config: FDConfig, local_rank: int, rank: int) -> WorkerBase:
    """根据平台获取对应的 Worker 实现"""
    if current_platform.is_cuda():
        from fastdeploy.worker.gpu_worker import GpuWorker
        return GpuWorker(fd_config=fd_config, local_rank=local_rank, rank=rank)
    if current_platform.is_xpu():
        from fastdeploy.worker.xpu_worker import XpuWorker
        return XpuWorker(fd_config=fd_config, local_rank=local_rank, rank=rank)
    # ... 其他平台
```

### 4.2 IPC 信号系统

Worker 通过共享内存信号与 Engine 进行同步：

```python
def init_health_status(self) -> None:
    """初始化 Worker 健康状态信号"""
    
    # 1. worker_ready_signal: Worker 就绪状态
    self.worker_ready_signal = IPCSignal(
        name="worker_ready_signal",
        suffix=self.parallel_config.engine_pid,
        create=False,  # 由 Engine 创建
    )
    self.worker_ready_signal.value[self.local_rank] = 1  # 标记就绪
    
    # 2. worker_healthy_live_signal: Worker 心跳
    self.worker_healthy_live_signal = IPCSignal(
        name="worker_healthy_live_signal",
        suffix=self.parallel_config.local_engine_worker_queue_port,
        create=False,
    )
    
    # 3. exist_task_signal: 任务存在信号
    self.exist_task_signal = IPCSignal(
        name="exist_task_signal",
        suffix=self.parallel_config.local_engine_worker_queue_port,
        create=False,
    )
    
    # 4. exist_prefill_task_signal: Prefill 任务信号
    self.exist_prefill_task_signal = IPCSignal(
        name="exist_prefill_task_signal",
        suffix=self.parallel_config.local_engine_worker_queue_port,
        create=False,
    )
```

### 4.3 核心事件循环

```python
def event_loop_normal(self) -> None:
    """Main event loop for Paddle Distributed Workers."""
    
    # 初始化 EPLB (专家负载均衡)
    self._init_eplb_signal()
    tp_size = self.parallel_config.tensor_parallel_size
    tp_rank = self.local_rank % tp_size
    
    while True:
        # ==================== 阶段1: EPLB 动态专家重排 ====================
        self._run_eplb(tp_rank)
        
        # ==================== 阶段2: 心跳更新 ====================
        self.worker_healthy_live_signal.value[tp_rank] = int(time.time())
        
        # ==================== 阶段3: TP Rank0 检测任务 ====================
        if tp_rank == 0:
            if self.task_queue.exist_tasks():
                self.exist_task_signal.value[0] = ExistTaskStatus.EXIST
        
        # ==================== 阶段4: TP Barrier 同步 ====================
        self._tp_barrier_wait() if tp_size > 1 else None
        
        # ==================== 阶段5: 获取并处理任务 ====================
        if self.exist_task_signal.value[0] == ExistTaskStatus.EXIST:
            tasks, read_finish = self.task_queue.get_tasks()
            
            if read_finish:
                self.exist_task_signal.value[0] = ExistTaskStatus.EMPTY
            
            # 解析任务
            req_dicts = []
            for req_dict, bsz in tasks:
                max_occupied_batch_index = int(bsz)
                req_dicts.extend(req_dict)
            
            # 预处理新任务
            self.worker.preprocess_new_task(req_dicts, max_occupied_batch_index)
        
        # ==================== 阶段6: 执行模型推理 ====================
        self.worker.execute_model(req_dicts, max_occupied_batch_index)
        
        # 更新 Prefill 状态信号
        self.exist_prefill_task_signal.value[0] = self.worker.exist_prefill()
```

---

## 5. 多卡协作机制

### 5.1 TP Barrier 同步

```python
def _tp_barrier_wait(self):
    """TP 组内同步屏障"""
    if current_platform.is_xpu():
        # XPU 使用进程级 Barrier
        self.task_queue.worker_process_tp_barrier.wait()
    else:
        # CUDA 使用 NCCL Barrier
        paddle.distributed.barrier(self.parallel_config.tp_group)
```

### 5.2 通信组初始化

```python
# fastdeploy/config.py -> ParallelConfig

def set_communicate_group(self):
    """初始化 TP/EP 通信组"""
    tp_gid_offset = envs.FD_TP_GROUP_GID_OFFSET
    
    # TP 组 (每个 DP rank 一个)
    dist.collective._set_custom_gid(self.data_parallel_rank + tp_gid_offset)
    self.tp_group = dist.new_group(
        range(
            self.data_parallel_rank * self.tensor_parallel_size,
            (self.data_parallel_rank + 1) * self.tensor_parallel_size,
        )
    )
    
    # EP 组 (所有卡共享)
    if self.enable_expert_parallel:
        dist.collective._set_custom_gid(self.data_parallel_size + tp_gid_offset)
        self.ep_group = dist.new_group(range(self.expert_parallel_size))
```

---

## 6. 完整流程图

### 6.1 Worker 启动流程

```mermaid
sequenceDiagram
    participant E as Engine
    participant WP as PaddleDisWorkerProc
    participant GW as GpuWorker
    participant MR as GPUModelRunner
    participant Model as Model

    E->>WP: 启动 Worker 进程
    WP->>GW: get_worker()
    WP->>WP: init_health_status()
    WP->>GW: init_device()
    GW->>GW: set CUDA device
    GW->>GW: use_custom_allreduce()
    GW->>MR: 创建 ModelRunner
    WP->>GW: load_model()
    GW->>MR: load_model()
    MR->>Model: 加载权重
    WP->>WP: initialize_kv_cache()
    GW->>GW: determine_available_memory()
    GW->>MR: update_share_input_block_num()
    WP->>WP: event_loop_normal()
```

### 6.2 推理执行流程 (多卡 TP)

```mermaid
sequenceDiagram
    participant E as Engine
    participant TQ as TaskQueue
    participant W0 as Worker (TP Rank 0)
    participant W1 as Worker (TP Rank 1)
    participant GPU0 as GPU 0
    participant GPU1 as GPU 1

    E->>TQ: put_tasks()
    
    Note over W0,W1: Event Loop
    
    W0->>TQ: exist_tasks()? ✓
    W0->>W0: set exist_task_signal = EXIST
    
    Note over W0,W1: TP Barrier (NCCL)
    W0->>W1: barrier()
    W1->>W0: barrier()
    
    W0->>TQ: get_tasks()
    W1->>TQ: get_tasks()
    
    W0->>W0: preprocess_new_task()
    W1->>W1: preprocess_new_task()
    
    Note over W0,W1: Model Forward (TP Split)
    
    W0->>GPU0: execute_model() [QKV 0:H/2]
    W1->>GPU1: execute_model() [QKV H/2:H]
    
    Note over W0,W1: AllReduce (Attention Output)
    GPU0->>GPU1: NCCL AllReduce
    GPU1->>GPU0: NCCL AllReduce
    
    Note over W0,W1: FFN Forward (TP Split)
    W0->>GPU0: FFN [0:ffn_dim/2]
    W1->>GPU1: FFN [ffn_dim/2:ffn_dim]
    
    Note over W0,W1: AllReduce (FFN Output)
    GPU0->>GPU1: NCCL AllReduce
    GPU1->>GPU0: NCCL AllReduce
    
    W0->>E: put_output() (Only TP Rank 0)
```

### 6.3 架构总览图

```mermaid
graph TB
    subgraph Engine进程
        API[API Server]
        SCH[Scheduler]
        EWQ[EngineWorkerQueue]
    end
    
    subgraph Worker进程组
        subgraph GPU0_Worker
            WP0[PaddleDisWorkerProc]
            GW0[GpuWorker]
            MR0[GPUModelRunner]
        end
        subgraph GPU1_Worker
            WP1[PaddleDisWorkerProc]
            GW1[GpuWorker]
            MR1[GPUModelRunner]
        end
    end
    
    subgraph IPC信号
        IPC1[exist_task_signal]
        IPC2[worker_ready_signal]
        IPC3[exist_prefill_signal]
    end
    
    subgraph GPU显存
        KV0[KV Cache GPU0]
        KV1[KV Cache GPU1]
        MODEL0[Model Weights GPU0]
        MODEL1[Model Weights GPU1]
    end
    
    API --> SCH
    SCH --> EWQ
    EWQ --> IPC1
    
    IPC1 --> WP0
    IPC1 --> WP1
    
    WP0 --> GW0 --> MR0
    WP1 --> GW1 --> MR1
    
    MR0 --> MODEL0
    MR0 --> KV0
    MR1 --> MODEL1
    MR1 --> KV1
    
    MR0 <-.->|NCCL AllReduce| MR1
```

---

## 7. GPUModelRunner 详解

### 7.1 核心组件

```python
# fastdeploy/worker/gpu_model_runner.py

class GPUModelRunner(ModelRunnerBase):
    def __init__(self, fd_config, device, device_id, rank, local_rank):
        # 1. 基础配置
        self.rank = rank
        self.local_rank = local_rank
        self.device_id = device_id
        
        # 2. 采样器
        self.sampler = Sampler(fd_config)  # 或 SpeculativeSampler
        
        # 3. 注意力后端
        self.attention_backend = get_attention_backend(fd_config)
        
        # 4. Guided Decoding (结构化输出)
        if fd_config.structured_outputs_config.guided_decoding_backend != "off":
            self.guided_backend = get_guided_backend(fd_config=fd_config)
        
        # 5. 初始化共享输入缓冲区
        self._init_share_inputs(max_num_seqs)
```

### 7.2 模型执行入口

```python
def execute_model(self, model_forward_batch, num_running_request):
    """执行一次模型 Forward"""
    
    # 1. 准备 ForwardMeta (位置信息、注意力 Mask 等)
    forward_meta = self._prepare_forward_meta(model_forward_batch)
    
    # 2. 执行模型 Forward
    hidden_states = self.model(
        input_ids=input_ids,
        position_ids=position_ids,
        forward_meta=forward_meta,
    )
    
    # 3. 采样下一个 Token
    next_tokens = self.sampler.sample(
        logits=hidden_states,
        sampling_metadata=sampling_metadata,
    )
    
    # 4. 返回输出
    return ModelRunnerOutput(
        req_ids=req_ids,
        next_tokens=next_tokens,
        ...
    )
```

---

## 8. 关键配置参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `tensor_parallel_size` | TP 并行度 | 1 |
| `data_parallel_size` | DP 并行度 | 1 |
| `disable_custom_all_reduce` | 禁用自定义 AllReduce | False |
| `gpu_memory_utilization` | GPU 显存利用率 | 0.9 |
| `max_num_seqs` | 最大并发序列数 | 256 |

---

## 9. 总结

FastDeploy 的 Worker 层次设计清晰：

1. **`WorkerBase`**: 抽象接口，定义统一规范
2. **`GpuWorker`**: NVIDIA GPU 具体实现，负责设备管理
3. **`PaddleDisWorkerProc`**: 分布式进程封装，实现事件循环和 IPC 通信
4. **`GPUModelRunner`**: 模型执行器，处理 Forward 和采样

多卡协作通过 **TP Group + NCCL Barrier + AllReduce** 实现同步，IPC 共享内存信号用于 Engine-Worker 之间的低延迟通信。
