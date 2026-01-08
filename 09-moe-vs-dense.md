# FastDeploy MOE vs Dense 模型推理差异详解

本文档深入分析 FastDeploy 在处理 **MOE (Mixture of Experts)** 模型与 **Dense** 模型时的架构差异、配置参数、以及底层实现细节。

---

## 1. 概述：Dense vs MOE

| 特性 | Dense 模型 | MOE 模型 |
|------|-----------|----------|
| **FFN 结构** | 单一大型 FFN | 多个小型 Expert FFN + Gate |
| **计算特点** | 所有参数参与计算 | 稀疏激活，每个 Token 只激活 TopK 个 Expert |
| **典型模型** | LLaMA, Qwen, ERNIE | DeepSeek-V2/V3, Mixtral, Qwen-MOE |
| **并行策略** | TP (Tensor Parallel) | TP + **EP (Expert Parallel)** |
| **通信模式** | AllReduce | AllReduce + **All2All (EP)** |

---

## 2. MOE 核心配置参数

### 2.1 ParallelConfig 中的 MOE 相关配置

```python
# fastdeploy/config.py -> ParallelConfig

class ParallelConfig:
    def __init__(self, args):
        # ========== EP (Expert Parallel) 配置 ==========
        self.expert_parallel_size = 1        # EP 并行度
        self.expert_parallel_rank = 0        # EP rank ID
        self.enable_expert_parallel = False  # 是否启用 EP
        
        # ========== Chunked MOE 配置 ==========
        self.enable_chunked_moe = False      # 是否启用分块 MOE
        self.chunked_moe_size = 256          # 分块大小
        
        # ========== Sequence Parallel MOE ==========
        self.disable_sequence_parallel_moe = False
        
        # 计算 EP size
        if self.enable_expert_parallel:
            self.expert_parallel_size = self.data_parallel_size * self.tensor_parallel_size
        else:
            self.expert_parallel_size = 1
        self.use_ep = self.expert_parallel_size > 1
        
        # Sequence Parallel MOE: 在 EP + TP 场景下启用
        self.use_sequence_parallel_moe = (
            (not self.disable_sequence_parallel_moe)
            and self.expert_parallel_size > 1
            and self.tensor_parallel_size > 1
        )
```

### 2.2 环境变量

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| `FD_MOE_BACKEND` | MOE 后端选择 (`cutlass`, `triton`, `deepgemm`) | `cutlass` |
| `FD_USE_PFCC_DEEP_EP` | 是否使用 PFCC 版本的 DeepEP | `0` |

---

## 3. MOE 层实现架构

### 3.1 文件结构

```
fastdeploy/model_executor/layers/moe/
├── __init__.py
├── moe.py                      # FusedMoE 主类
├── ep.py                       # DeepEP 引擎封装
├── fused_moe_cutlass_backend.py   # Cutlass Group GEMM 后端
├── fused_moe_triton_backend.py    # Triton 后端
├── fused_moe_deepgemm_backend.py  # DeepGEMM FP8 后端
├── fused_moe_backend_base.py      # 后端基类
└── routing_indices_cache.py       # 路由缓存
```

### 3.2 FusedMoE 层核心

```python
# fastdeploy/model_executor/layers/moe/moe.py

class FusedMoE(nn.Layer):
    """
    FusedMoE is a layer that performs MoE computation.
    """
    
    def __init__(
        self,
        fd_config,
        num_experts: int = -1,          # 专家总数 (如 256)
        top_k: int = -1,                 # 每个 Token 激活的专家数 (如 8)
        topk_method: str = "",           # TopK 方法 ("noaux_tc" for DeepSeek-V3)
        topk_group: int = -1,            # TopK 分组
        n_group: int = -1,               # 专家分组数
        routed_scaling_factor: float = 1.0,
        layer_idx: int = -1,
        moe_intermediate_size: int = -1,
        ...
    ):
        # ========== 并行配置 ==========
        self.tp_rank = fd_config.parallel_config.tensor_parallel_rank
        self.tp_size = fd_config.parallel_config.tensor_parallel_size
        self.ep_size = fd_config.parallel_config.expert_parallel_size
        self.ep_rank = fd_config.parallel_config.expert_parallel_rank
        
        # NOTE: EP 模式下，MOE 层内部 TP 设为 1
        if self.ep_size > 1:
            self.tp_size = 1
            self.tp_rank = 0
        
        # 本地专家数 = 总专家数 / EP size
        self.num_local_experts = self.num_experts // self.ep_size
        
        # ========== 选择计算后端 ==========
        self.use_method = envs.FD_MOE_BACKEND.lower()
        
        if moe_quant_config and moe_quant_config.get_quant_method(self):
            self.quant_method = moe_quant_config.get_quant_method(self)
        else:
            self.quant_method = get_moe_method(self)  # Cutlass/Triton/DeepGEMM
        
        # ========== EP 初始化 ==========
        if self.ep_size > 1:
            self.quant_method.init_ep(self)
```

### 3.3 MOE Forward 策略

```python
# fastdeploy/model_executor/layers/moe/moe.py

def forward(self, x, gate, forward_meta=None):
    """MOE Forward 入口"""
    token_num = x.shape[0]
    
    # 策略选择
    if self.ep_size > 1 and self.attn_tp_size > 1 and (not use_sequence_parallel_moe):
        # EP + TP 模式: 使用 AllGather 收集所有 Token
        out = self.forward_split_allgather(x, gate)
        
    elif self.fd_config.parallel_config.use_ep and self.enable_chunked_moe:
        # Chunked MOE: 分块处理大批量
        out = self.forward_chunked_moe(x, gate, forward_meta)
        
    else:
        # 正常模式 (TP Only 或纯 EP)
        out = self.forward_normal(x, gate, forward_meta)
    
    # TP AllReduce
    if self.reduce_results and self.tp_size > 1:
        out = tensor_model_parallel_all_reduce(out, self.tp_group)
    
    return out
```

---

## 4. Expert 路由与 TopK 选择

### 4.1 DeepSeek-V3 风格的路由算法

```python
# fastdeploy/model_executor/layers/moe/moe.py

def get_moe_scores(
    gating_output: paddle.Tensor,
    n_group,
    topk_group,
    top_k,
    routed_scaling_factor,
    e_score_correction_bias,
    renormalize: bool = False,
    expert_id_to_ep_rank_array: paddle.Tensor = None,  # 冗余 Expert 映射
    ...
) -> paddle.Tensor:
    """
    计算 MOE 路由分数，使用 e_score_correction_bias 校正
    """
    # 1. Sigmoid 激活
    scores = paddle.nn.functional.sigmoid(gating_output)
    
    # 2. 添加校正偏置 (用于负载均衡)
    scores_with_bias = scores + e_score_correction_bias
    
    # 3. TopK 选择
    if expert_id_to_ep_rank_array is None:
        # 标准 TopK
        scores, topk_values, topk_idx = noaux_tc(
            scores, scores_with_bias,
            n_group, topk_group, top_k,
            renormalize, routed_scaling_factor,
        )
    else:
        # 支持冗余 Expert 的 TopK
        scores, topk_values, topk_idx = noaux_tc_redundant(
            scores, scores_with_bias,
            expert_id_to_ep_rank_array,
            expert_in_rank_num_list,
            tokens_per_expert_stats_list,
            n_group, topk_group, top_k,
            renormalize, routed_scaling_factor,
            redundant_ep_rank_num_plus_one,
        )
    
    return scores, topk_values, topk_idx
```

---

## 5. DeepEP: Expert Parallel 通信引擎

### 5.1 DeepEP 缓冲区管理

```python
# fastdeploy/model_executor/layers/moe/ep.py

class DeepEPBuffer:
    """DeepEP 缓冲区管理"""
    
    def __init__(
        self,
        group,
        hidden_size: int,
        num_experts: int,
        ep_size: int,
        num_max_dispatch_tokens_per_rank: int,
        splitwise_role: str,
        moe_phase: MoEPhase,  # "prefill" or "decode"
        use_internode_ll_two_stage: bool = False,
        top_k: int = 8,
    ):
        self.group = group
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.ep_size = ep_size
        
        # 预计算缓冲区大小
        self._compute_buffer_sizes()
    
    def _compute_buffer_sizes(self, param_bytes: int = 2):
        """计算 NVLink 和 RDMA 缓冲区大小"""
        hidden_bytes = self.hidden_size * param_bytes  # bf16 or fp16
        
        # Dispatch/Combine 配置
        for config in (
            deep_ep.Buffer.get_dispatch_config(self.group.world_size),
            deep_ep.Buffer.get_combine_config(self.group.world_size),
        ):
            self.num_nvl_bytes = max(
                config.get_nvl_buffer_size_hint(hidden_bytes, self.group.world_size),
                self.num_nvl_bytes
            )
            self.num_rdma_bytes = max(
                config.get_rdma_buffer_size_hint(hidden_bytes, self.group.world_size),
                self.num_rdma_bytes
            )
        
        # Low Latency 模式 (Decode 阶段)
        if self.moe_phase.phase == "decode":
            num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
                self.num_max_dispatch_tokens_per_rank,
                self.hidden_size,
                self.ep_size,
                self.num_experts,
            )
            self.num_rdma_bytes = max(self.num_rdma_bytes, num_rdma_bytes)
```

### 5.2 DeepEP 引擎

```python
class DeepEPEngine:
    """DeepEP 引擎 (单例模式)"""
    
    def __init__(self, num_max_dispatch_tokens_per_rank, hidden_size, num_experts, ep_size, ...):
        self.buffer = DeepEPBuffer(...)
        self.buffer.create_buffer()
        
    def low_latency_dispatch(self, hidden_states, topk_idx, ...):
        """低延迟 Dispatch (Decode 阶段)
        
        将 Token 按照路由结果分发到对应的 Expert 所在的 GPU
        """
        return self.deepep_engine.low_latency_dispatch(
            hidden_states, topk_idx, 
            self.buffer.num_max_dispatch_tokens_per_rank,
            self.num_experts,
            use_fp8=use_fp8,
            ...
        )
        
    def low_latency_combine(self, hidden_states, topk_idx, topk_weights, handle):
        """低延迟 Combine
        
        将各 Expert 的输出按照路由结果聚合回原始 Token 位置
        """
        return self.deepep_engine.low_latency_combine(
            hidden_states, topk_idx, topk_weights, handle,
            ...
        )
```

---

## 6. MOE 计算后端详解

### 6.1 Cutlass Group GEMM 后端

```python
# fastdeploy/model_executor/layers/moe/fused_moe_cutlass_backend.py

class CutlassMoEMethod(UnquantizedFusedMoEMethod):
    """使用 Cutlass Group GEMM 计算 MOE"""
    
    def compute_ffn(
        self,
        layer: nn.Layer,
        permute_input: paddle.Tensor,
        token_nums_per_expert: paddle.Tensor,
        expert_idx_per_token: paddle.Tensor,
        ...
    ):
        """
        Cutlass 实现的 Expert FFN 计算
        """
        ffn_out = fastdeploy.model_executor.ops.gpu.moe_expert_ffn(
            permute_input,
            token_nums_per_expert,
            layer.up_gate_proj_weight,  # [num_experts, 2*intermediate_size, hidden_size]
            layer.down_proj_weight,     # [num_experts, hidden_size, intermediate_size]
            dequant_scale,
            layer.up_gate_proj_bias,
            layer.up_gate_proj_weight_scale,
            layer.down_proj_weight_scale,
            layer.down_proj_in_scale,
            expert_idx_per_token,
            self.moe_quant_type,
            used_in_ep_low_latency,
            estimate_total_token_nums,
            hadamard_block_size,
            layer.activation,  # "swiglu"
        )
        return ffn_out
```

### 6.2 EP Prefill 流程

```python
def apply_ep_prefill(self, layer, x, gate, ...):
    """EP Prefill 执行流程 (高吞吐模式)"""
    
    # 1. Gate 计算 & TopK 选择
    gate_out = gate(x.cast("float32"))
    topk_idx, topk_weights = self.ep_prefill_runner.moe_select(layer, gate_out)
    
    # 2. EP Dispatch (All2All 通信)
    recv_x, recv_topk_idx, recv_topk_weights, recv_num_tokens_per_expert_list, handle, event = \
        self.ep_prefill_runner.dispatch(x, topk_idx, topk_weights)
    
    # 3. 等待通信完成
    if self.ep_prefill_runner.ep_engine.async_finish:
        event.current_stream_wait()
    
    # 4. 本地 Expert FFN 计算 (Group GEMM)
    if token_all_num > 0:
        permute_input, permute_indices, ... = ep_moe_expert_dispatch(recv_x, recv_topk_idx, ...)
        ffn_out = self.compute_ffn(layer, permute_input, recv_num_tokens_per_expert_list_cumsum, ...)
        tmp_ffn_out = ep_moe_expert_combine(ffn_out, dst_weights, permute_indices, ...)
    
    # 5. EP Combine (All2All 通信)
    tmp_ffn_out, event = self.ep_prefill_runner.combine(tmp_ffn_out, handle, recv_topk_weights)
    
    return tmp_ffn_out
```

### 6.3 EP Decode 流程

```python
def apply_ep_decode(self, layer, x, gate, ...):
    """EP Decode 执行流程 (低延迟模式)"""
    
    # 1. Gate 计算 & TopK 选择
    gate_out = gate(x.cast("float32"))
    topk_idx, topk_weights = self.ep_decoder_runner.moe_select(layer, gate_out)
    
    # 2. EP Low-Latency Dispatch
    permute_input, token_nums_per_expert, handle = self.ep_decoder_runner.dispatch(
        x, topk_idx, topk_weights,
        expertwise_scale=expertwise_scale,
        use_fp8=use_fp8,
        quant_group_size=quant_group_size,
    )
    
    # 3. 本地 Expert FFN 计算
    ffn_out = self.compute_ffn(
        layer, permute_input,
        token_nums_per_expert.cast("int64"),
        expert_idx_per_token,
        used_in_ep_low_latency=True,
        estimate_total_token_nums=estimate_total_token_nums,
        dequant_scale=dequant_scale,
    )
    
    # 4. EP Low-Latency Combine
    return self.ep_decoder_runner.combine(
        ffn_out, topk_idx, topk_weights, handle,
        quant_group_size=quant_group_size
    )
```

---

## 7. DeepGEMM FP8 后端

DeepGEMM 是专为 FP8 量化优化的 Group GEMM 实现：

```python
# fastdeploy/model_executor/layers/moe/fused_moe_deepgemm_backend.py

class DeepGEMMFP8MoEMethod(UnquantizedFusedMoEMethod):
    """使用 DeepGEMM 进行 FP8 MOE 计算"""
    
    def compute_ffn(self, layer, permute_input, token_nums_per_expert, ...):
        # DeepGEMM 针对 FP8 (E4M3) 优化
        # 支持 Per-Token / Per-Expert 量化
        ...
```

---

## 8. Dense vs MOE 数据流对比

### 8.1 Dense 模型数据流

```mermaid
graph LR
    A[Input Hidden] --> B[QKV Projection]
    B --> C[Attention]
    C --> D[Output Projection]
    D --> E[AllReduce TP]
    E --> F[FFN Up+Gate]
    F --> G[SwiGLU]
    G --> H[FFN Down]
    H --> I[AllReduce TP]
    I --> J[Output]
```

### 8.2 MOE 模型数据流 (EP 模式)

```mermaid
graph TB
    A[Input Hidden] --> B[QKV Projection]
    B --> C[Attention]
    C --> D[Output Projection]
    D --> E[AllReduce TP]
    
    E --> F[Gate Network]
    F --> G[TopK Selection]
    G --> H{EP Dispatch}
    
    H -->|All2All| I1[Expert 0-63 on GPU0]
    H -->|All2All| I2[Expert 64-127 on GPU1]
    H -->|All2All| I3[Expert 128-191 on GPU2]
    H -->|All2All| I4[Expert 192-255 on GPU3]
    
    I1 --> J{EP Combine}
    I2 --> J
    I3 --> J
    I4 --> J
    
    J -->|All2All| K[Output]
```

---

## 9. EPLB: 动态专家负载均衡

### 9.1 概述

EPLB (Expert Parallel Load Balancing) 用于动态调整 Expert 在 GPU 间的分布，解决负载不均衡问题。

```python
# fastdeploy/worker/worker_process.py

def _init_eplb_signal(self):
    if not self.eplb_config.enable_eplb:
        return
    
    # 专家负载统计
    self.experts_manager = RedundantExpertManager(
        rank=self.local_rank,
        ep_size=self.ranks,
        fd_config=self.fd_config,
    )
    
    # 专家 Token 统计信号
    experts_token_stats = np.zeros(
        (num_hidden_layers, num_experts),
        dtype=np.int32,
    )
    self.local_experts_token_stats_array = IPCSignal(
        name="local_experts_token_stats",
        array=experts_token_stats,
        ...
    )
```

### 9.2 动态重排流程

```python
def _run_eplb(self, tp_rank):
    """运行 EPLB 动态专家重排"""
    
    # 1. 收集专家负载统计
    new_stats_array, _, _, _ = self.worker.get_model().redundant_table_manger.get_expert_tokens_stats()
    self.local_experts_token_stats_array.value[:] = new_stats_array[:]
    
    # 2. 检查是否需要重排
    if self.signal_update_weight_from_tensor_array.value[0] == 1:
        # 3. 更新权重
        self.update_weights_from_tensor(self.mmap_infos)
        
        # 4. 更新 Expert 映射表
        rank_expert_list, logical_to_physical_map, expert_count = \
            self.experts_manager.get_ep_rank_to_expert_id_list()
        self.worker.get_model().redundant_table_manger.update_expert_rank_table(
            rank_expert_list, logical_to_physical_map, expert_count
        )
```

---

## 10. 性能优化技术

### 10.1 Chunked MOE

对于大批量 Prefill，分块处理以减少内存峰值：

```python
if self.enable_chunked_moe:
    out = self.forward_chunked_moe(x, gate, forward_meta)
```

### 10.2 Routing Replay

缓存路由结果以支持 Speculative Decoding：

```python
if self.enable_routing_replay:
    save_routing_to_buffer(topk_idx, topk_weights, layer_idx)
```

### 10.3 FP8 量化

```python
# W4AFp8 量化
if self.moe_quant_type == "w4afp8":
    permute_input, dequant_scale = permute_input
```

---

## 11. 配置示例

### 11.1 Dense 模型 (TP=4)

```bash
python -m fastdeploy.entrypoints.openai.api_server \
    --model PaddlePaddle/Qwen2.5-7B-Instruct \
    --tensor-parallel-size 4
```

### 11.2 MOE 模型 (EP=8)

```bash
python -m fastdeploy.entrypoints.openai.api_server \
    --model deepseek-ai/DeepSeek-V3-Base \
    --tensor-parallel-size 1 \
    --data-parallel-size 8 \
    --enable-expert-parallel
```

---

## 12. 总结

| 维度 | Dense | MOE |
|------|-------|-----|
| **FFN 计算** | 单次大 GEMM | Group GEMM (多 Expert 并行) |
| **并行策略** | TP Only | TP + EP |
| **通信** | AllReduce | AllReduce + All2All |
| **内存** | 参数量大 | 激活内存大 (路由表、缓冲区) |
| **后端** | 标准 GEMM | Cutlass/Triton/DeepGEMM |
| **优化** | - | EPLB, Chunked MOE, Routing Replay |
