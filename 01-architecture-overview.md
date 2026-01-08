# FastDeploy V1 PD 分离架构总览

## 1. V0 与 V1 架构简要对比

在深入分析 V1 之前，先简要说明两个版本的核心差异：

| 特性 | V0 | V1 |
|------|------|------|
| 调度器 | `splitwise_scheduler` 或 `dp_scheduler` | `local_scheduler` + `Router` |
| 请求分发 | 由 splitwise_scheduler 集中调度 | 由 Router 进行负载均衡分发 |
| PD 通信 | 基于 Redis 的分布式调度 | ZMQ 直接通信 |

**版本判断逻辑**（来源：[config.py#L2026-L2030](../fastdeploy/config.py#L2026-L2030)）：

```python
# There are two methods for splitwise deployment:
# 1. v0 splitwise_scheduler or dp_scheduler
# 2. v1 local_scheduler + router
self.splitwise_version = None
if self.scheduler_config.name in ("splitwise", "dp"):
    self.splitwise_version = "v0"
elif self.scheduler_config.name == "local" and self.router_config and self.router_config.router:
    self.splitwise_version = "v1"
```

**本文档后续内容仅针对 V1 版本进行分析。**

---

## 2. V1 架构概述

V1 PD 分离架构采用 **Router + Prefill 节点 + Decode 节点** 的三层设计：

```
                    ┌─────────────────────────────────────────────────────────────┐
                    │                         Client                              │
                    └─────────────────────────────────────────────────────────────┘
                                                │
                                                │ HTTP Request
                                                ▼
                    ┌─────────────────────────────────────────────────────────────┐
                    │                         Router                              │
                    │  - 接收客户端请求                                              │
                    │  - 管理 Prefill/Decode 实例注册                               │
                    │  - 构建 disaggregate_info                                   │
                    │  - 并行转发请求到 P/D 实例                                     │
                    └─────────────────────────────────────────────────────────────┘
                                │                               │
                   ┌────────────┘                               └────────────┐
                   │ HTTP + disaggregate_info                   HTTP + disaggregate_info
                   ▼                                                         ▼
    ┌──────────────────────────────────┐              ┌──────────────────────────────────┐
    │        Prefill Instance          │              │        Decode Instance           │
    │  - 处理 prompt 的首次计算           │    ZMQ      │  - 接收 prefill 结果               │
    │  - 生成第一个 token                │ ◄─────────► │  - 持续生成后续 tokens              │
    │  - 发送 KV Cache 信息              │   通信      │  - 返回最终响应给 Router            │
    └──────────────────────────────────┘              └──────────────────────────────────┘
                   │                                                         │
                   │               KV Cache Transfer (IPC/RDMA)              │
                   └─────────────────────────────────────────────────────────┘
```

---

## 3. 核心组件概览

### 3.1 Router（路由层）

**入口文件**：`fastdeploy/router/launch.py`

**启动命令**：
```bash
python -m fastdeploy.router.launch \
    --port ${ROUTER_PORT} \
    --splitwise
```

**核心职责**：
- 接收客户端 HTTP 请求
- 维护 Prefill/Decode 实例列表
- 选择合适的 P/D 实例对
- 构建 `disaggregate_info`（PD 分离关键信息）
- 并行转发请求到 P/D 实例
- 健康检查与实例管理

### 3.2 Prefill Instance（预填充实例）

**入口文件**：`fastdeploy/entrypoints/openai/api_server.py`

**启动命令**：
```bash
python -m fastdeploy.entrypoints.openai.api_server \
    --model ${MODEL_NAME} \
    --port ${P_PORT} \
    --splitwise-role "prefill" \
    --router "0.0.0.0:${ROUTER_PORT}"
```

**核心职责**：
- 处理 prompt 的首次计算（Prefill 阶段）
- 生成第一个 token
- 预分配 KV Cache 资源
- 通过 ZMQ 通知 Decode 实例
- 传输 KV Cache 到 Decode 实例

### 3.3 Decode Instance（解码实例）

**入口文件**：同上

**启动命令**：
```bash
python -m fastdeploy.entrypoints.openai.api_server \
    --model ${MODEL_NAME} \
    --port ${D_PORT} \
    --splitwise-role "decode" \
    --router "0.0.0.0:${ROUTER_PORT}"
```

**核心职责**：
- 接收 Prefill 实例的任务通知
- 预分配 Decode 阶段的 KV Cache 资源
- 接收 KV Cache 数据
- 持续自回归生成后续 tokens
- 将结果返回给 Router

---

## 4. 关键配置参数

### 4.1 Router 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--host` | str | "0.0.0.0" | 绑定地址 |
| `--port` | int | 9000 | 绑定端口 |
| `--splitwise` | bool | False | 启用 splitwise 模式 |
| `--request-timeout-secs` | int | 1800 | 请求超时时间 |

### 4.2 实例参数

| 参数 | 类型 | 说明 |
|------|------|------|
| `--splitwise-role` | str | 角色：`prefill`、`decode`、`mixed` |
| `--router` | str | Router 地址，如 `"0.0.0.0:9000"` |
| `--pd-comm-port` | int | PD 通信端口（ZMQ） |
| `--rdma-comm-ports` | list | RDMA 通信端口列表 |

---

## 5. 实例注册信息

当 P/D 实例启动后，会向 Router 注册自身信息：

```python
# 来源：config.py#L2037-L2048
self.register_info = {
    "role": self.scheduler_config.splitwise_role,  # prefill / decode
    "host_ip": self.host_ip,
    "port": port,                                   # API Server 端口
    "connector_port": self.cache_config.local_pd_comm_port,  # ZMQ 通信端口
    "rdma_ports": self.cache_config.local_rdma_comm_ports,
    "engine_worker_queue_port": self.parallel_config.local_engine_worker_queue_port,
    "device_ids": self.local_device_ids,
    "transfer_protocol": transfer_protocol,         # ["ipc"] 或 ["rdma"]
    "tp_size": self.parallel_config.tensor_parallel_size,
}
```

---

## 6. 文档导航

| 文档 | 内容 |
|------|------|
| [02-request-flow.md](02-request-flow.md) | 请求数据流详解 |
| [03-core-components.md](03-core-components.md) | 核心组件详解 |
| [04-threads-processes.md](04-threads-processes.md) | 进程与线程模型 |
| [05-pd-communication.md](05-pd-communication.md) | PD 通信机制 |
| [06-diagrams.md](06-diagrams.md) | 架构图与流程图 |
