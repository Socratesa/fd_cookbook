# V1 PD 分离架构图与流程图

本文档提供 V1 PD 分离架构的可视化图表，使用 Mermaid 格式绘制。

---

## 1. 系统架构图

### 1.1 整体架构

```mermaid
graph TB
    subgraph Client["客户端"]
        C[HTTP Client]
    end

    subgraph Router["Router 层"]
        R[Router<br/>端口: 52700]
        R --> |管理| PS[Prefill 实例列表]
        R --> |管理| DS[Decode 实例列表]
    end

    subgraph Prefill["Prefill Instance"]
        subgraph P_API["API Server 进程"]
            P_ALLM[AsyncLLM]
        end
        
        subgraph P_Engine["EngineService 进程"]
            P_Sched[Scheduler]
            P_RM[ResourceManagerV1]
            P_SC[SplitwiseConnector]
            P_TP[TokenProcessor]
        end
        
        subgraph P_Worker["Worker 进程"]
            P_W[GpuWorker<br/>ModelRunner]
        end
        
        subgraph P_Cache["Cache Manager 进程"]
            P_CM[CacheTransferManager]
        end
    end

    subgraph Decode["Decode Instance"]
        subgraph D_API["API Server 进程"]
            D_ALLM[AsyncLLM]
        end
        
        subgraph D_Engine["EngineService 进程"]
            D_Sched[Scheduler]
            D_RM[ResourceManagerV1]
            D_SC[SplitwiseConnector]
            D_TP[TokenProcessor]
            D_DL[Decode 处理线程]
        end
        
        subgraph D_Worker["Worker 进程"]
            D_W[GpuWorker<br/>ModelRunner]
        end
        
        subgraph D_Cache["Cache Manager 进程"]
            D_CM[CacheTransferManager]
        end
    end

    C -->|HTTP POST| R
    R -->|HTTP + disaggregate_info| P_API
    R -->|HTTP + disaggregate_info| D_API
    
    P_SC <-->|ZMQ TCP| D_SC
    P_CM <-->|IPC/RDMA| D_CM
    
    D_API -->|HTTP Response| R
    R -->|HTTP Response| C

    style Router fill:#f9f,stroke:#333,stroke-width:2px
    style Prefill fill:#bbf,stroke:#333,stroke-width:2px
    style Decode fill:#bfb,stroke:#333,stroke-width:2px
```

### 1.2 进程层次结构

```mermaid
graph TB
    subgraph Instance["P/D Instance"]
        API[API Server 主进程<br/>PID: 1000]
        
        API -->|multiprocessing| Engine[EngineService 子进程<br/>PID: 1001]
        
        Engine -->|subprocess| W1[Worker 进程 0<br/>PID: 1002]
        Engine -->|subprocess| W2[Worker 进程 1<br/>PID: 1003]
        
        Engine -->|subprocess| CM1[Cache Manager 0<br/>PID: 1004]
        Engine -->|subprocess| CM2[Cache Manager 1<br/>PID: 1005]
    end
    
    note1[进程数 = tensor_parallel_size]
    W1 -.-> note1
    CM1 -.-> note1
```

---

## 2. 请求数据流时序图

### 2.1 完整请求流程

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant R as Router
    participant P as Prefill Instance
    participant D as Decode Instance
    participant PCM as Prefill Cache Manager
    participant DCM as Decode Cache Manager

    C->>R: HTTP POST /v1/chat/completions
    
    Note over R: handle_splitwise_request()<br/>选择 P/D 实例对<br/>构建 disaggregate_info
    
    par 并行发送
        R->>P: HTTP + disaggregate_info
        R->>D: HTTP + disaggregate_info
    end
    
    Note over P: 请求进入调度器队列
    
    P->>P: preallocate_resource_in_p()<br/>预分配 Prefill KV Cache
    
    P->>D: ZMQ "prefill" 消息<br/>请求 Decode 分配资源
    
    Note over D: _decode_process_splitwise_requests()
    
    D->>D: preallocate_resource_in_d()<br/>预分配 Decode KV Cache
    
    D->>P: ZMQ "cache_sync" 消息<br/>确认资源分配
    
    P->>PCM: send_cache_info_to_messager()<br/>发送 Cache 任务
    
    PCM-->>DCM: KV Cache 传输 (IPC/RDMA)
    
    Note over P: 执行 Prefill 推理<br/>生成第一个 token
    
    P->>D: ZMQ "decode" 消息<br/>发送第一个 token
    
    Note over D: add_prefilled_request()<br/>开始 Decode 生成
    
    loop Decode 循环
        D->>D: 生成 token
        D-->>R: HTTP 流式响应
        R-->>C: HTTP 流式响应
    end
    
    D->>R: HTTP 最终响应
    R->>C: HTTP 最终响应
```

### 2.2 资源分配详细流程

```mermaid
sequenceDiagram
    autonumber
    participant PS as Prefill 调度线程
    participant PSC as Prefill SplitwiseConnector
    participant DSC as Decode SplitwiseConnector
    participant DDL as Decode 处理线程
    participant DRM as Decode ResourceManager

    PS->>PS: scheduler.get_requests()
    PS->>PS: preallocate_resource_in_p()
    
    PS->>PSC: send_splitwise_tasks()
    PSC->>PSC: current_request_ids[req_id] = "init"
    
    PSC->>DSC: ZMQ "prefill" 消息
    
    DSC->>DSC: _handle_prefill()
    DSC->>DDL: put_disaggregated_tasks()
    
    DDL->>DDL: _fetch_requests()
    DDL->>DRM: preallocate_resource_in_d()
    
    alt 资源充足
        DRM-->>DDL: True
        DDL->>DSC: send_cache_info_to_prefill()
        DSC->>PSC: ZMQ "cache_sync" (finished)
    else 资源不足
        DRM-->>DDL: False
        DDL->>DSC: send_cache_info_to_prefill(error)
        DSC->>PSC: ZMQ "cache_sync" (error_msg)
    end
    
    PSC->>PSC: current_request_ids[req_id] = result
    PS->>PSC: check_decode_allocated()
    PSC-->>PS: (status, msg)
```

---

## 3. 进程/线程创建时序图

### 3.1 Prefill 实例启动流程

```mermaid
sequenceDiagram
    autonumber
    participant Main as API Server 主进程
    participant ALLM as AsyncLLM
    participant ESC as EngineServiceClient
    participant ES as EngineService 子进程
    participant W as Worker 子进程
    participant CM as Cache Manager 子进程

    Main->>Main: python -m fastdeploy.entrypoints.openai.api_server
    Main->>ALLM: AsyncLLM.from_engine_args()
    
    ALLM->>ESC: EngineServiceClient.__init__()
    ALLM->>ESC: start()
    
    ESC->>ES: multiprocessing.Process(run_engine)
    activate ES
    
    ES->>ES: EngineService.__init__()
    Note over ES: 创建 Scheduler<br/>创建 ResourceManagerV1<br/>创建 SplitwiseConnector<br/>创建 TokenProcessor
    
    ES->>ES: start()
    ES->>ES: start_worker_service()
    
    ES->>W: subprocess.Popen (×TP_SIZE)
    activate W
    W->>W: event_loop_normal()
    
    ES->>CM: launch_cache_manager (×TP_SIZE)
    activate CM
    CM->>CM: 传输事件循环
    
    ES->>ES: 启动调度线程
    ES->>ES: 启动 Token 处理线程
    ES->>ES: 启动 PD 通信线程
    ES->>ES: 启动注册线程
    
    Note over ES: 所有组件就绪
    
    ES-->>ESC: IPC Signal: loaded_model_signal=1
    ESC-->>ALLM: Engine Ready
    ALLM-->>Main: Ready to serve
```

### 3.2 线程启动顺序

```mermaid
graph LR
    subgraph EngineService["EngineService 进程"]
        Start[start()] --> WSS[start_worker_service]
        WSS --> ST[启动调度线程<br/>_schedule_request_to_worker_v1]
        ST --> TPT[启动 Token 处理线程<br/>process_sampling_results_use_zmq]
        TPT --> PDT[启动 PD 通信线程<br/>start_receiver]
        PDT --> ZT[启动 ZMQ 线程<br/>sender/receiver]
        ZT --> RT[启动注册线程<br/>_register_to_router]
        
        subgraph Decode_Only["仅 Decode 实例"]
            RT --> DPT[启动 Decode 处理线程<br/>_decode_process_splitwise_requests]
        end
    end
    
    style Decode_Only fill:#fbb,stroke:#333,stroke-width:2px
```

---

## 4. Worker 事件循环图

### 4.1 Worker 主循环

```mermaid
flowchart TB
    Start([event_loop_normal 开始]) --> Health[更新健康状态时间戳]
    Health --> CheckTP{tp_rank == 0?}
    
    CheckTP -->|是| CheckQueue{任务队列有任务?}
    CheckTP -->|否| Barrier
    
    CheckQueue -->|是| SetSignal[设置 exist_task_signal = EXIST]
    CheckQueue -->|否| Barrier
    SetSignal --> Barrier
    
    Barrier[TP 同步屏障] --> CheckExist{exist_task_signal == EXIST?}
    
    CheckExist -->|是| GetTasks[获取任务: task_queue.get_tasks]
    CheckExist -->|否| Execute
    
    GetTasks --> ResetSignal[重置信号: exist_task_signal = EMPTY]
    ResetSignal --> PreProcess[预处理: preprocess_new_task]
    PreProcess --> Execute
    
    Execute[执行推理: execute_model] --> UpdatePrefill[更新 exist_prefill_task_signal]
    UpdatePrefill --> Health
    
    style Start fill:#9f9,stroke:#333
    style Execute fill:#f9f,stroke:#333,stroke-width:2px
```

### 4.2 调度线程循环（Prefill）

```mermaid
flowchart TB
    Start([_schedule_request_to_worker_v1 开始]) --> CheckQueue{队列有任务?}
    
    CheckQueue -->|是| Sleep1[sleep 0.001s]
    Sleep1 --> CheckQueue
    
    CheckQueue -->|否| Fetch[提交 _fetch_request 到线程池]
    
    subgraph FetchRequest["_fetch_request()"]
        FR_Start[获取请求] --> FR_Prefill{splitwise_role == prefill?}
        FR_Prefill -->|是| FR_Alloc[preallocate_resource_in_p]
        FR_Alloc --> FR_Send[send_splitwise_tasks]
        FR_Send --> FR_Wait[check_decode_allocated]
        FR_Wait --> FR_Cache[send_cache_info_to_messager]
        FR_Cache --> FR_Add[add_request_in_p]
        FR_Prefill -->|否| FR_Normal[常规处理]
    end
    
    Fetch --> Schedule[resource_manager.schedule]
    Schedule --> CheckTasks{有任务?}
    
    CheckTasks -->|是| SendWorker[engine_worker_queue.put_tasks]
    CheckTasks -->|否| CheckQueue
    SendWorker --> CheckQueue
    
    style FetchRequest fill:#bbf,stroke:#333,stroke-width:2px
```

---

## 5. PD 通信状态机

### 5.1 Prefill 端状态机

```mermaid
stateDiagram-v2
    [*] --> Idle: 初始化
    
    Idle --> WaitSchedule: 有待处理请求
    WaitSchedule --> Allocating: 获取请求
    
    Allocating --> SendingTask: preallocate_resource_in_p 成功
    Allocating --> Error: 分配失败
    
    SendingTask --> WaitingDecode: send_splitwise_tasks
    
    state WaitingDecode {
        [*] --> Polling
        Polling --> Polling: sleep 0.001s
        Polling --> Timeout: 超时
        Polling --> GotResponse: 收到 cache_sync
    }
    
    WaitingDecode --> SendCache: GotResponse (finished)
    WaitingDecode --> Error: GotResponse (error) / Timeout
    
    SendCache --> Executing: send_cache_info_to_messager
    Executing --> SendFirstToken: Prefill 完成
    SendFirstToken --> Idle: send_first_token
    
    Error --> Idle: 返回错误响应
```

### 5.2 Decode 端状态机

```mermaid
stateDiagram-v2
    [*] --> Listening: 初始化
    
    state DecodeLoop {
        [*] --> Fetching
        Fetching --> Processing: 获取到任务
        Fetching --> Fetching: 无任务，继续等待
        
        Processing --> AllocatingD: Request 类型
        Processing --> AddingPrefilled: RequestOutput 类型
        
        AllocatingD --> SendConfirm: 分配成功
        AllocatingD --> SendError: 分配失败
        
        SendConfirm --> Fetching: send_cache_info_to_prefill
        SendError --> Fetching: send_cache_info_to_prefill (error)
        
        AddingPrefilled --> Decoding: add_prefilled_request
        Decoding --> Fetching: 继续生成
    }
    
    Listening --> DecodeLoop: 收到 ZMQ 消息
```

---

## 6. KV Cache 传输流程

### 6.1 IPC 传输（同节点）

```mermaid
sequenceDiagram
    participant PE as Prefill Engine
    participant PW as Prefill Worker
    participant PCM as Prefill Cache Manager
    participant DCM as Decode Cache Manager
    participant DW as Decode Worker
    participant DE as Decode Engine

    PE->>PCM: put_cache_info (block_ids, dest_info)
    
    PCM->>PCM: 准备共享内存名称<br/>key_caches_L_rank0.device0
    
    PCM->>PCM: set_data_ipc()<br/>共享 GPU 内存句柄
    
    Note over PCM,DCM: 同节点：使用 cudaIpcMemHandle
    
    DCM->>DCM: unset_data_ipc()<br/>映射共享内存
    
    DCM->>DCM: swap_cache_batch()<br/>拷贝 KV Cache
    
    DCM->>DE: 通知传输完成
```

### 6.2 RDMA 传输（跨节点）

```mermaid
sequenceDiagram
    participant PE as Prefill Engine
    participant PCM as Prefill Cache Manager
    participant Network as RDMA Network
    participant DCM as Decode Cache Manager
    participant DE as Decode Engine

    PE->>PCM: put_cache_info (block_ids, dest_info)
    
    PCM->>PCM: 将 GPU Cache 复制到 Pinned Memory
    
    PCM->>Network: RDMA Write<br/>(zero-copy)
    
    Note over Network: 高带宽低延迟传输
    
    Network->>DCM: 数据到达 Pinned Memory
    
    DCM->>DCM: 将 Pinned Memory 复制到 GPU Cache
    
    DCM->>DE: 通知传输完成
```

---

## 7. 组件依赖关系图

```mermaid
graph TB
    subgraph External["外部"]
        Client[Client]
    end
    
    subgraph RouterLayer["Router 层"]
        Router
    end
    
    subgraph EngineLayer["Engine 层"]
        EngineService
        AsyncLLM
        
        EngineService --> Scheduler
        EngineService --> ResourceManagerV1
        EngineService --> SplitwiseConnector
        EngineService --> TokenProcessor
        EngineService --> EngineWorkerQueue
        
        AsyncLLM --> EngineService
    end
    
    subgraph WorkerLayer["Worker 层"]
        PaddleDisWorkerProc
        GpuWorker
        ModelRunner
        
        PaddleDisWorkerProc --> GpuWorker
        GpuWorker --> ModelRunner
    end
    
    subgraph CacheLayer["Cache 层"]
        CacheTransferManager
        PrefixCacheManager
        
        CacheTransferManager --> PrefixCacheManager
    end
    
    Client --> Router
    Router --> AsyncLLM
    
    EngineService --> PaddleDisWorkerProc
    EngineService --> CacheTransferManager
    
    SplitwiseConnector -.->|ZMQ| SplitwiseConnector
    CacheTransferManager -.->|IPC/RDMA| CacheTransferManager
    
    style RouterLayer fill:#f9f
    style EngineLayer fill:#bbf
    style WorkerLayer fill:#bfb
    style CacheLayer fill:#fbb
```

---

## 8. 配置关系图

```mermaid
graph TB
    subgraph Config["配置参数"]
        SC[SchedulerConfig]
        PC[ParallelConfig]
        CC[CacheConfig]
        RC[RouterConfig]
    end
    
    subgraph Instance["实例配置"]
        Role[splitwise_role<br/>prefill/decode/mixed]
        TPSize[tensor_parallel_size]
        DPSize[data_parallel_size]
        PDPort[pd_comm_port]
        RDMAPort[rdma_comm_ports]
    end
    
    SC --> Role
    PC --> TPSize
    PC --> DPSize
    CC --> PDPort
    CC --> RDMAPort
    
    subgraph Decision["决策"]
        Version{splitwise_version}
        Protocol{transfer_protocol}
    end
    
    Role --> Version
    RC --> Version
    
    Version -->|local + router| V1[V1 版本]
    
    Protocol -->|同节点| IPC[IPC]
    Protocol -->|跨节点| RDMA[RDMA]
    
    style V1 fill:#9f9,stroke:#333,stroke-width:2px
```

---

## 9. 错误处理流程

```mermaid
flowchart TB
    subgraph ErrorHandling["错误处理"]
        Start([请求处理]) --> PreAlloc{Prefill 资源分配}
        
        PreAlloc -->|成功| SendTask[发送任务到 Decode]
        PreAlloc -->|失败| PE[Prefill 错误响应]
        
        SendTask --> WaitDecode{等待 Decode 确认}
        
        WaitDecode -->|成功| Continue[继续处理]
        WaitDecode -->|超时| TE[超时错误响应]
        WaitDecode -->|资源不足| RE[资源错误响应]
        
        Continue --> Prefill[执行 Prefill]
        Prefill --> Transfer{Cache 传输}
        
        Transfer -->|成功| Decode[执行 Decode]
        Transfer -->|失败| CE[Cache 错误响应]
        
        Decode --> Response[返回响应]
        
        PE --> Cleanup[资源清理]
        TE --> Cleanup
        RE --> Cleanup
        CE --> Cleanup
        Cleanup --> Done([完成])
        Response --> Done
    end
    
    style PE fill:#fbb
    style TE fill:#fbb
    style RE fill:#fbb
    style CE fill:#fbb
```

---

## 10. 使用说明

### 10.1 查看 Mermaid 图表

这些图表使用 Mermaid 格式编写，可以在以下环境中渲染：

1. **GitHub**: 直接在 README 或 Markdown 文件中显示
2. **VS Code**: 安装 "Markdown Preview Mermaid Support" 扩展
3. **Typora**: 原生支持 Mermaid
4. **在线编辑器**: [Mermaid Live Editor](https://mermaid.live/)

### 10.2 图表类型说明

| 图表类型 | 用途 |
|----------|------|
| `graph` | 架构图、依赖关系图 |
| `sequenceDiagram` | 时序图、交互流程 |
| `flowchart` | 流程图、循环逻辑 |
| `stateDiagram` | 状态机 |
