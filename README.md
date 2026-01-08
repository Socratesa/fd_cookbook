# FastDeploy V1 PD 分离架构文档

## 概述

本系列文档详细分析 FastDeploy V1 版本的 Prefill-Decode (PD) 分离架构实现。

**V1 版本特征**：使用 `local_scheduler` + `Router` 的架构设计，通过 Router 进行请求分发，Prefill 和 Decode 实例通过 ZMQ 进行通信。

---

## 文档目录

| 序号 | 文档 | 内容 |
|:----:|------|------|
| 1 | [01-architecture-overview.md](01-architecture-overview.md) | **架构总览** - V1 架构设计、核心组件概览、关键配置参数 |
| 2 | [02-request-flow.md](02-request-flow.md) | **请求数据流** - 从 Client → Router → P/D 实例的完整数据流程 |
| 3 | [03-core-components.md](03-core-components.md) | **核心组件详解** - Router、EngineService、SplitwiseConnector、ResourceManagerV1 等关键类 |
| 4 | [04-threads-processes.md](04-threads-processes.md) | **进程与线程模型** - 进程层次结构、线程创建时机、协作方式 |
| 5 | [05-pd-communication.md](05-pd-communication.md) | **PD 通信机制** - ZMQ 消息传递、KV Cache 传输（IPC/RDMA） |
| 6 | [06-diagrams.md](06-diagrams.md) | **架构图与流程图** - Mermaid 格式的可视化图表 |
| 7 | [07-data-parallelism.md](07-data-parallelism.md) | **数据并行原理** - DP 使用方式、Router 注册与分发机制、与 V0 对比 |
| 8 | [08-worker-architecture.md](08-worker-architecture.md) | **Worker 层详解** - GpuWorker、GPUModelRunner、多卡协作、事件循环 |
| 9 | [09-moe-vs-dense.md](09-moe-vs-dense.md) | **MOE vs Dense** - FusedMoE 实现、DeepEP 通信、Cutlass/DeepGEMM 后端 |
| 10 | [10-tp-ep-parallelism.md](10-tp-ep-parallelism.md) | **TP/EP 并行策略** - Tensor Parallel、Expert Parallel、CustomAllreduce |

---

## 快速导航

### 如果你想了解...

- **整体架构和设计理念** → [01-architecture-overview.md](01-architecture-overview.md)
- **一个请求是如何被处理的** → [02-request-flow.md](02-request-flow.md)
- **各个类的职责和代码位置** → [03-core-components.md](03-core-components.md)
- **进程/线程是如何创建和协作的** → [04-threads-processes.md](04-threads-processes.md)
- **Prefill 和 Decode 如何通信** → [05-pd-communication.md](05-pd-communication.md)
- **可视化的架构图** → [06-diagrams.md](06-diagrams.md)

---

## 核心代码位置索引

### Router 相关
- [fastdeploy/router/router.py](../fastdeploy/router/router.py) - Router 主类
- [fastdeploy/router/utils.py](../fastdeploy/router/utils.py) - InstanceInfo、InstanceRole
- [fastdeploy/router/launch.py](../fastdeploy/router/launch.py) - 启动入口

### Engine 相关
- [fastdeploy/engine/common_engine.py](../fastdeploy/engine/common_engine.py) - EngineService
- [fastdeploy/engine/async_llm.py](../fastdeploy/engine/async_llm.py) - AsyncLLM
- [fastdeploy/engine/sched/resource_manager_v1.py](../fastdeploy/engine/sched/resource_manager_v1.py) - ResourceManagerV1
- [fastdeploy/engine/request.py](../fastdeploy/engine/request.py) - Request、RequestOutput

### Splitwise 相关
- [fastdeploy/splitwise/splitwise_connector.py](../fastdeploy/splitwise/splitwise_connector.py) - SplitwiseConnector

### Worker 相关
- [fastdeploy/worker/worker_process.py](../fastdeploy/worker/worker_process.py) - PaddleDisWorkerProc
- [fastdeploy/worker/gpu_worker.py](../fastdeploy/worker/gpu_worker.py) - GpuWorker

### 通信相关
- [fastdeploy/inter_communicator/engine_worker_queue.py](../fastdeploy/inter_communicator/engine_worker_queue.py) - EngineWorkerQueue
- [fastdeploy/cache_manager/cache_transfer_manager.py](../fastdeploy/cache_manager/cache_transfer_manager.py) - CacheTransferManager

### Token 处理
- [fastdeploy/output/token_processor.py](../fastdeploy/output/token_processor.py) - TokenProcessor

---

## 启动脚本示例

### 单卡 TP1 部署

```bash
# 启动 Router
python -m fastdeploy.router.launch --port 52700 --splitwise

# 启动 Prefill (GPU 0)
CUDA_VISIBLE_DEVICES=0 python -m fastdeploy.entrypoints.openai.api_server \
    --model PaddlePaddle/ERNIE-4.5-0.3B-Paddle \
    --port 52400 \
    --splitwise-role prefill \
    --router 0.0.0.0:52700

# 启动 Decode (GPU 1)
CUDA_VISIBLE_DEVICES=1 python -m fastdeploy.entrypoints.openai.api_server \
    --model PaddlePaddle/ERNIE-4.5-0.3B-Paddle \
    --port 52500 \
    --splitwise-role decode \
    --router 0.0.0.0:52700
```

### 数据并行 DP2 部署

参考 [examples/splitwise/start_v1_dp2.sh](../examples/splitwise/start_v1_dp2.sh)

---

## 关键数据结构

### disaggregate_info

Router 构建并注入到请求中的 PD 分离信息：

```python
disaggregate_info = {
    "prefill_ip": "192.168.1.1",          # Prefill 实例 IP
    "decode_ip": "192.168.1.2",            # Decode 实例 IP
    "prefill_connector_port": 52401,       # Prefill ZMQ 端口
    "decode_connector_port": 52501,        # Decode ZMQ 端口
    "decode_device_ids": ["0", "1"],       # Decode GPU 设备 ID
    "decode_rdma_ports": ["12345"],        # Decode RDMA 端口
    "transfer_protocol": "ipc",            # 传输协议：ipc 或 rdma
    "decode_tp_size": 2,                   # Decode 张量并行大小
}
```

---

## 版本信息

- **文档版本**: 1.0
- **分析目标**: FastDeploy V1 PD 分离架构
- **生成日期**: 2026-01-08
