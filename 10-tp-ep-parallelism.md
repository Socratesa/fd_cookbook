# FastDeploy TP 与 EP 并行策略详解

本文档深入分析 FastDeploy 中的 **Tensor Parallelism (TP)** 和 **Expert Parallelism (EP)** 两种并行策略的实现原理、多卡协作机制、以及配置方式。

---

## 1. 并行策略概览

| 并行策略 | 缩写 | 适用场景 | 切分维度 | 通信原语 |
|----------|------|----------|----------|----------|
| Tensor Parallelism | TP | 单模型多卡 | 权重 (hidden/head) | AllReduce, AllGather |
| Expert Parallelism | EP | MOE 模型 | Expert | All2All |
| Data Parallelism | DP | 多副本 | 请求/Batch | 无 (独立) |

---

## 2. Tensor Parallelism (TP) 详解

### 2.1 TP 原理

TP 将模型的**权重矩阵**沿特定维度切分到多张 GPU，每张卡只存储和计算部分权重。

**切分策略：**
- **QKV Projection**: 按 `num_heads` 切分 → 每卡处理 `num_heads / tp_size` 个头
- **Output Projection**: 按 `hidden_size` 切分 → 需要 AllReduce
- **FFN Up/Gate**: 按 `intermediate_size` 切分
- **FFN Down**: 按 `hidden_size` 切分 → 需要 AllReduce

### 2.2 TP 通信组初始化

```python
# fastdeploy/config.py -> ParallelConfig

def set_communicate_group(self):
    """初始化 TP 通信组"""
    
    # 每个 DP rank 有独立的 TP 组
    # 使用自定义 group id 避免冲突
    tp_gid_offset = envs.FD_TP_GROUP_GID_OFFSET
    dist.collective._set_custom_gid(self.data_parallel_rank + tp_gid_offset)
    
    # 创建 TP 组
    # 例如: DP=2, TP=4 时
    # DP rank 0 的 TP 组: [0, 1, 2, 3]
    # DP rank 1 的 TP 组: [4, 5, 6, 7]
    self.tp_group = dist.new_group(
        range(
            self.data_parallel_rank * self.tensor_parallel_size,
            (self.data_parallel_rank + 1) * self.tensor_parallel_size,
        )
    )
    
    dist.collective._set_custom_gid(None)
```

### 2.3 TP AllReduce 实现

```python
# fastdeploy/distributed/communication.py

_TP_AR = None  # 全局 CustomAllreduce 实例

def use_custom_allreduce(custom_all_reduce_max_bytes: int = 8192 * 1024):
    """启用自定义 AllReduce (使用 IPC 共享内存加速)"""
    hcg = fleet.get_hybrid_communicate_group()
    model_parallel_group = hcg.get_model_parallel_group()
    global _TP_AR
    from fastdeploy.distributed.custom_all_reduce import CustomAllreduce
    _TP_AR = CustomAllreduce(model_parallel_group, custom_all_reduce_max_bytes)


def tensor_model_parallel_all_reduce(
    input_: paddle.Tensor,
    group_: paddle.distributed.communication.group.Group = None,
) -> paddle.Tensor:
    """TP AllReduce 入口"""
    if input_.shape[0] == 0:
        return input_
    
    global _TP_AR
    if _TP_AR is not None and _TP_AR.should_custom_ar(input_):
        # 使用自定义 AllReduce (小数据量时更快)
        input_ = _TP_AR.custom_all_reduce(input_)
    elif paddle.in_dynamic_mode():
        # 使用 NCCL AllReduce
        if group_ is not None:
            dist.all_reduce(input_, group=group_)
        else:
            hcg = fleet.get_hybrid_communicate_group()
            mp_group = hcg.get_model_parallel_group()
            dist.all_reduce(input_, group=mp_group)
    else:
        dist.all_reduce(input_)
    
    return input_
```

### 2.4 CustomAllreduce 实现

```python
# fastdeploy/distributed/custom_all_reduce/custom_all_reduce.py

class CustomAllreduce:
    """
    基于 IPC 共享内存的自定义 AllReduce 实现
    比 NCCL 在小数据量时更快
    """
    
    _SUPPORTED_WORLD_SIZES = [2, 4, 6, 8]
    
    def __init__(self, group: Group, max_size: int = 8192 * 1024) -> None:
        self.group = group
        rank = dist.get_rank(group=self.group)
        world_size = dist.get_world_size(group=self.group)
        
        if world_size not in CustomAllreduce._SUPPORTED_WORLD_SIZES:
            return
        
        # ========== 创建 IPC 共享缓冲区 ==========
        
        # Meta 缓冲区: 同步元数据 + 中间结果
        self.meta_ptrs = self.create_shared_buffer(group, meta_size() + max_size)
        
        # Buffer: 预注册的 IPC 缓冲区
        self.buffer_ptrs = self.create_shared_buffer(group, max_size)
        
        # Rank Data: 存储所有 rank 的 IPC 指针
        self.rank_data = paddle.empty([8 * 1024 * 1024], dtype=paddle.uint8)
        
        self.max_size = max_size
        self.world_size = world_size
        self.full_nvlink = True  # 假设全 NVLink 连接
        
        # 初始化 CUDA 自定义 AllReduce
        self._ptr = init_custom_all_reduce(
            self.meta_ptrs, self.rank_data, rank, self.full_nvlink
        )
        register_buffer(self._ptr, self.buffer_ptrs)
    
    @staticmethod
    def create_shared_buffer(group: Group, size_in_bytes: int) -> List[int]:
        """创建跨进程共享的 CUDA 内存缓冲区"""
        lib = cuda_wrapper.CudaRTLibrary()
        
        # 1. 分配 CUDA 内存
        pointer = lib.cudaMalloc(size_in_bytes)
        
        # 2. 获取 IPC Handle
        handle = lib.cudaIpcGetMemHandle(pointer)
        
        # 3. All-Gather 收集所有 rank 的 handle
        handles = []
        dist.all_gather_object(handles, handle, group=group)
        
        # 4. 打开其他 rank 的 IPC 内存
        rank = dist.get_rank(group=group)
        pointers: List[int] = []
        for i, h in enumerate(handles):
            if i == rank:
                pointers.append(pointer.value)
            else:
                pointers.append(lib.cudaIpcOpenMemHandle(h).value)
        
        return pointers
    
    def should_custom_ar(self, inp: paddle.Tensor):
        """判断是否使用自定义 AllReduce"""
        inp_size = inp.shape[0] * inp.shape[1] * inp.element_size()
        
        # 要求字节数是 16 的倍数
        if inp_size % 16 != 0:
            return False
        
        # 对于 2 卡或全 NVLink，小于 max_size 时使用自定义 AR
        if self.world_size == 2 or self.full_nvlink:
            return inp_size < self.max_size
        
        return False
    
    def custom_all_reduce(self, inp: paddle.Tensor) -> paddle.Tensor:
        """执行自定义 AllReduce"""
        out = paddle.empty_like(inp)
        all_reduce(inp, out, self._ptr, self.buffer_ptrs[self.rank], self.max_size)
        return out
```

### 2.5 TP Barrier 同步

```python
# fastdeploy/worker/worker_process.py

def _tp_barrier_wait(self):
    """TP 组内同步屏障"""
    if current_platform.is_xpu():
        # XPU 使用进程级 Barrier
        self.task_queue.worker_process_tp_barrier.wait()
    else:
        # CUDA 使用 NCCL Barrier
        paddle.distributed.barrier(self.parallel_config.tp_group)
```

---

## 3. Expert Parallelism (EP) 详解

### 3.1 EP 原理

EP 将 MOE 模型的 **Expert** 切分到多张 GPU，每张卡只存储部分 Expert 的权重。

**切分策略：**
- 假设有 256 个 Expert，EP=8
- 每张卡存储 256/8 = 32 个 Expert
- GPU 0: Expert 0-31
- GPU 1: Expert 32-63
- ...
- GPU 7: Expert 224-255

### 3.2 EP 通信组初始化

```python
# fastdeploy/config.py -> ParallelConfig

def set_communicate_group(self):
    # EP 组 (所有卡共享一个组)
    if self.enable_expert_parallel:
        dist.collective._set_custom_gid(self.data_parallel_size + tp_gid_offset)
        
        # EP 组包含所有参与的 rank
        self.ep_group = dist.new_group(range(self.expert_parallel_size))
        
        dist.collective._set_custom_gid(None)
```

### 3.3 EP Size 计算

```python
# fastdeploy/config.py

# EP size = DP size × TP size
if self.enable_expert_parallel:
    self.expert_parallel_size = self.data_parallel_size * self.tensor_parallel_size
else:
    self.expert_parallel_size = 1

self.use_ep = self.expert_parallel_size > 1
```

### 3.4 EP 与 TP 的关系

```python
# fastdeploy/model_executor/layers/moe/moe.py -> FusedMoE

# NOTE: EP 模式下，MOE 层内部的 TP 设为 1
# 因为 Expert 已经通过 EP 切分了
if self.ep_size > 1:
    self.tp_size = 1
    self.tp_rank = 0

# 本地 Expert 数 = 总 Expert 数 / EP size
self.num_local_experts = self.num_experts // self.ep_size
```

---

## 4. DeepEP: EP 通信引擎

### 4.1 DeepEP Buffer 创建

```python
# fastdeploy/model_executor/layers/moe/ep.py

class DeepEPBuffer:
    def create_buffer(self):
        """根据角色和阶段创建 DeepEP 缓冲区"""
        
        if self.splitwise_role == "mixed":
            # Mixed 模式: 低延迟缓冲区
            self.deepep_buffer = deep_ep.Buffer(
                self.group,
                self.num_nvl_bytes,
                self.num_rdma_bytes,
                low_latency_mode=True,
                num_qps_per_rank=24,
            )
            self.deepep_buffer.set_num_sms(14)
            
        else:
            if self.moe_phase.phase == "decode":
                # Decode: 低延迟模式
                self._create_low_latency_buffer()
                
            elif self.moe_phase.phase == "prefill":
                # Prefill: 高吞吐模式
                self.deepep_buffer = deep_ep.Buffer(
                    self.group,
                    self.num_nvl_bytes,
                    self.num_rdma_bytes,
                    low_latency_mode=True,
                    num_qps_per_rank=24,
                )
```

### 4.2 EP Dispatch/Combine

```python
# EP Dispatch: 将 Token 分发到对应 Expert 所在的 GPU
def dispatch(self, x, topk_idx, topk_weights, ...):
    """
    All2All 通信: 每张卡发送 Token 到目标 Expert 所在的卡
    """
    return self.deepep_engine.low_latency_dispatch(
        hidden_states=x,
        topk_idx=topk_idx,
        num_max_dispatch_tokens_per_rank=self.buffer.num_max_dispatch_tokens_per_rank,
        num_experts=self.num_experts,
        use_fp8=use_fp8,
        ...
    )


# EP Combine: 将 Expert 输出聚合回原始 Token 位置
def combine(self, hidden_states, topk_idx, topk_weights, handle, ...):
    """
    All2All 通信: 将计算结果发送回原始 Token 所在的卡
    """
    return self.deepep_engine.low_latency_combine(
        hidden_states=hidden_states,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        handle=handle,
        ...
    )
```

---

## 5. Sequence Parallel MOE

当同时启用 TP 和 EP 时，可以使用 Sequence Parallel MOE 优化：

```python
# fastdeploy/config.py

# 启用条件: EP > 1 且 TP > 1 且未禁用
self.use_sequence_parallel_moe = (
    (not self.disable_sequence_parallel_moe)
    and self.expert_parallel_size > 1
    and self.tensor_parallel_size > 1
)
```

**Sequence Parallel MOE 数据流：**
```
AllGather → QKV → Attention → All2All → FFN (Expert) → All2All → Output
```

---

## 6. 多卡协作流程图

### 6.1 TP 协作流程

```mermaid
sequenceDiagram
    participant GPU0 as GPU 0 (TP Rank 0)
    participant GPU1 as GPU 1 (TP Rank 1)
    participant GPU2 as GPU 2 (TP Rank 2)
    participant GPU3 as GPU 3 (TP Rank 3)
    
    Note over GPU0,GPU3: QKV Projection (按 Head 切分)
    GPU0->>GPU0: QKV [Head 0-7]
    GPU1->>GPU1: QKV [Head 8-15]
    GPU2->>GPU2: QKV [Head 16-23]
    GPU3->>GPU3: QKV [Head 24-31]
    
    Note over GPU0,GPU3: Attention (独立计算)
    GPU0->>GPU0: Attention
    GPU1->>GPU1: Attention
    GPU2->>GPU2: Attention
    GPU3->>GPU3: Attention
    
    Note over GPU0,GPU3: Output Projection + AllReduce
    GPU0->>GPU1: AllReduce
    GPU1->>GPU2: AllReduce
    GPU2->>GPU3: AllReduce
    GPU3->>GPU0: AllReduce
    
    Note over GPU0,GPU3: FFN Up+Gate (按 intermediate_size 切分)
    GPU0->>GPU0: FFN [0:ffn_dim/4]
    GPU1->>GPU1: FFN [ffn_dim/4:ffn_dim/2]
    GPU2->>GPU2: FFN [ffn_dim/2:3*ffn_dim/4]
    GPU3->>GPU3: FFN [3*ffn_dim/4:ffn_dim]
    
    Note over GPU0,GPU3: FFN Down + AllReduce
    GPU0->>GPU1: AllReduce
    GPU1->>GPU2: AllReduce
    GPU2->>GPU3: AllReduce
    GPU3->>GPU0: AllReduce
```

### 6.2 EP 协作流程

```mermaid
sequenceDiagram
    participant GPU0 as GPU 0 (Expert 0-31)
    participant GPU1 as GPU 1 (Expert 32-63)
    participant GPU2 as GPU 2 (Expert 64-95)
    participant GPU3 as GPU 3 (Expert 96-127)
    
    Note over GPU0,GPU3: 1. Gate 计算 & TopK 选择
    GPU0->>GPU0: TopK → [E5, E67, E100]
    GPU1->>GPU1: TopK → [E12, E55, E88]
    GPU2->>GPU2: TopK → [E3, E70, E120]
    GPU3->>GPU3: TopK → [E25, E60, E99]
    
    Note over GPU0,GPU3: 2. EP Dispatch (All2All)
    GPU0->>GPU0: Send to E5 (local)
    GPU0->>GPU2: Send to E67
    GPU0->>GPU3: Send to E100
    
    GPU1->>GPU0: Send to E12
    GPU1->>GPU1: Send to E55 (local)
    GPU1->>GPU2: Send to E88
    
    GPU2->>GPU0: Send to E3
    GPU2->>GPU2: Send to E70 (local)
    GPU2->>GPU3: Send to E120
    
    GPU3->>GPU0: Send to E25
    GPU3->>GPU1: Send to E60
    GPU3->>GPU3: Send to E99 (local)
    
    Note over GPU0,GPU3: 3. Expert FFN 计算
    GPU0->>GPU0: FFN(E5, E12, E3, E25)
    GPU1->>GPU1: FFN(E55, E60)
    GPU2->>GPU2: FFN(E67, E88, E70)
    GPU3->>GPU3: FFN(E100, E120, E99)
    
    Note over GPU0,GPU3: 4. EP Combine (All2All)
    GPU0->>GPU0: Recv from E5
    GPU2->>GPU0: Recv from E67
    GPU3->>GPU0: Recv from E100
    
    GPU0->>GPU1: Recv from E12
    GPU1->>GPU1: Recv from E55
    GPU2->>GPU1: Recv from E88
```

---

## 7. 配置指南

### 7.1 TP Only (推荐用于 Dense 模型)

```bash
# 4 卡 TP
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m fastdeploy.entrypoints.openai.api_server \
    --model PaddlePaddle/Qwen2.5-7B-Instruct \
    --tensor-parallel-size 4
```

### 7.2 EP Only (推荐用于 MOE 模型)

```bash
# 8 卡 EP
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m fastdeploy.entrypoints.openai.api_server \
    --model deepseek-ai/DeepSeek-V3-Base \
    --tensor-parallel-size 1 \
    --data-parallel-size 8 \
    --enable-expert-parallel
```

### 7.3 TP + EP (大规模部署)

```bash
# 2 节点，每节点 8 卡
# TP=4, DP=4, EP=16
python -m fastdeploy.entrypoints.openai.api_server \
    --model deepseek-ai/DeepSeek-V3-Base \
    --tensor-parallel-size 4 \
    --data-parallel-size 4 \
    --enable-expert-parallel
```

---

## 8. 关键配置参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--tensor-parallel-size` | TP 并行度 | 1 |
| `--data-parallel-size` | DP 并行度 | 1 |
| `--enable-expert-parallel` | 启用 EP | False |
| `--disable-custom-all-reduce` | 禁用自定义 AllReduce | False |
| `--enable-chunked-moe` | 启用分块 MOE | False |
| `--disable-sequence-parallel-moe` | 禁用序列并行 MOE | False |

---

## 9. 总结

| 维度 | TP | EP |
|------|----|----|
| **适用模型** | Dense (LLaMA, Qwen) | MOE (DeepSeek, Mixtral) |
| **切分维度** | Weight (hidden/head) | Expert |
| **通信原语** | AllReduce | All2All |
| **通信量** | O(batch × seq × hidden) | O(batch × seq × hidden × top_k) |
| **实现复杂度** | 低 | 高 (需要 DeepEP) |
| **负载均衡** | 自然均衡 | 需要 EPLB |

**最佳实践：**
- Dense 模型: 使用 TP
- MOE 模型: 优先使用 EP，大规模部署时可结合 TP
- 启用 CustomAllreduce 可以加速 TP 通信 (小数据量)
- MOE 模型建议开启 EPLB 进行动态负载均衡
