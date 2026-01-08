# FastDeploy V1 数据并行 (Data Parallelism) 原理与实现

在 FastDeploy V1 (Router + LocalScheduler) 架构下，数据并行 (Data Parallelism, DP) 的实现方式与 V0 有显著不同。V1 采用了更加解耦的微服务架构，通过中心化的 Router 进行任务分发，而实际的计算资源（Worker）则是无状态（或弱状态）对等的。

## 1. 用户视角：如何使用

在 V1 模式下，用户**不需要编写任何特殊的并行代码**，也不需要在代码中指定复杂的 device map。用户只需要在启动服务时遵守简单的配置规则即可。

### 启动方式
实现数据并行的核心在于**启动多个同角色的实例**，并将它们都指向同一个 Router 地址。

参考 `examples/splitwise/start_v1_dp2.sh` 脚本：

1.  **启动 Router**:
    ```bash
    python -m fastdeploy.router.launch --port 9000 --splitwise
    ```

2.  **启动多个 Prefill 实例 (DP=2)**:
    *   启动实例 A (Port 8001)，指定 `--router 0.0.0.0:9000`
    *   启动实例 B (Port 8002)，指定 `--router 0.0.0.0:9000`
    *   它们都会向 Router 注册为 `PREFILL` 角色。

3.  **启动多个 Decode 实例 (DP=2)**:
    *   启动实例 C (Port 9001)，指定 `--router 0.0.0.0:9000`
    *   启动实例 D (Port 9002)，指定 `--router 0.0.0.0:9000`
    *   它们都会向 Router 注册为 `DECODE` 角色。

**用户需要做的特殊操作仅限于：**
*   规划好端口号。
*   确保所有 Worker 能够网络连通 Router。
*   通过 `--router` 参数指明归属。

---

## 2. 实现原理

V1 的数据并行完全在 **Router** 层通过负载均衡（Load Balancing）实现。

### 2.1 注册机制 (Registration)

当每个 Engine 实例（Worker）启动时，它会主动向 `router` 发送一个 HTTP POST 请求到 `/register` 接口。

*   **上报信息**: 包含自身的 IP、端口、角色 (Prefill/Decode)、TP Size、节点信息等。
*   **Router 维护**: Router 在内存中维护了两个列表：
    *   `self.prefill_servers`: 可用的 Prefill 实例列表。
    *   `self.decode_servers`: 可用的 Decode 实例列表。

### 2.2 任务分发 (Request Dispatch)

当客户端请求发送给 Router 时，Router 需要决定将这个请求发给哪一对 (Prefill + Decode) 组合。

*   **代码位置**: `fastdeploy/router/router.py` -> `select_pd()`
*   **当前策略**: **随机负载均衡 (Random Load Balancing)**
    ```python
    async def select_pd(self):
        # ...
        pidx = random.randint(0, len(self.prefill_servers) - 1)
        didx = random.randint(0, len(self.decode_servers) - 1)
        return self.prefill_servers[pidx], self.decode_servers[didx]
    ```
    Router 会从所有注册的 Prefill 列表中随机选一个，从 Decode 列表中随机选一个。

*   **请求转发**: Router 选中实例后，会将请求同时转发给这两个选中的实例。这两个实例在这次请求处理中就组成了一个临时的 Pipeline。

### 2.3 健康检查 (Health Check)

为了保证并行的健壮性，Router 运行一个后台任务 `monitor_instance_health`。
*   它每隔几秒轮询所有注册实例的 `/health` 接口。
*   如果某个实例挂掉（HTTP 非 200），Router 会将其从列表中移除。
*   这使得 V1 架构下的 DP 具有动态伸缩的能力：你可以随时启动新的 Worker 加入集群，或者停掉某些 Worker，只要不是全部停掉，服务依然可用。

---

## 3. V0 vs V1 差异对比

| 特性 | V0 模式 (SplitwiseScheduler) | V1 模式 (Router + LocalScheduler) |
| :--- | :--- | :--- |
| **调度核心** | **全局调度器 (Global Scheduler)**。Scheduler 掌握所有 GPU 的状态，直接管理 Request 到 Device 的映射。 | **完全解耦**。Router 负责分发（Dispatch），Engine 内部的 LocalScheduler 负责执行调度。 |
| **数据并行实现** | 调度器内部逻辑。通常需要复杂的配置来定义 Cluster 拓扑，扩缩容困难。 | **微服务注册制**。启动即注册，下线即注销。天然支持动态扩缩容。 |
| **负载均衡策略** | 可能基于通过全局状态感知的复杂策略。 | 目前基于简单的**随机 (Random)** 策略（未来可扩展为 Least Connection 等）。 |
| **通信复杂度** | 调度器组件复杂，耦合度高。 | Router 逻辑极简，专注于分发和健康管理。 |
| **扩容方式** | 可能需要重启调度器或更新静态配置。 | **热插拔**。直接启动新进程指向 Router 即可通过 DP 增加吞吐量。 |

## 4. 总结

在 V1 架构中，数据并行（DP）被简化为**“多实例+负载均衡”**的问题。
*   **对于用户**：几乎透明，甚至比普通分布式系统更简单，只需多起几个进程。
*   **对于开发者**：实现位于 `fastdeploy/router/router.py`，核心是维护实例列表和选择策略（Selection Strategy）。目前策略虽简单（随机），但架构上允许未来轻松替换为更高级的策略（如通过该 Worker 的排队长度来做加权轮询）。
