# V1 PD 通信机制详解

本文档详细分析 Prefill 和 Decode 实例之间的通信机制，包括 ZMQ 消息传递、KV Cache 传输等。

---

## 1. 通信机制总览

### 1.1 通信层次

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            应用层通信                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │              SplitwiseConnector (ZMQ TCP)                            │   │
│  │  - Prefill → Decode: 任务请求、第一个 token                            │   │
│  │  - Decode → Prefill: 资源分配确认                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            数据层传输                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │              CacheTransferManager                                    │   │
│  │  - IPC (共享内存): 同节点 KV Cache 传输                                │   │
│  │  - RDMA: 跨节点 KV Cache 传输                                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 通信协议选择

**文件位置**：[router.py#L177-L186](../fastdeploy/router/router.py#L177-L186)

```python
# Router 决定传输协议
is_same_node = prefill_server.host_ip == decode_server.host_ip
is_support_ipc = "ipc" in prefill_server.transfer_protocol and "ipc" in decode_server.transfer_protocol
is_same_tp_size = prefill_server.tp_size == decode_server.tp_size
use_ipc = is_same_node and is_support_ipc and is_same_tp_size

disaggregate_info = {
    # ...
    "transfer_protocol": "ipc" if use_ipc else "rdma",
    # ...
}
```

| 条件 | 协议 | 优点 |
|------|------|------|
| 同节点 + 支持 IPC + 相同 TP | IPC | 零拷贝，延迟极低 |
| 其他情况 | RDMA | 高带宽，低延迟 |

---

## 2. ZMQ 通信详解

### 2.1 网络拓扑

```
Prefill Instance                              Decode Instance
┌────────────────────────┐                   ┌────────────────────────┐
│   SplitwiseConnector   │                   │   SplitwiseConnector   │
│                        │                   │                        │
│  ┌──────────────────┐  │                   │  ┌──────────────────┐  │
│  │  ROUTER Socket   │  │◄─────TCP─────────►│  │  ROUTER Socket   │  │
│  │  (recv msgs)     │  │                   │  │  (recv msgs)     │  │
│  └──────────────────┘  │                   │  └──────────────────┘  │
│                        │                   │                        │
│  ┌──────────────────┐  │                   │  ┌──────────────────┐  │
│  │  DEALER Sockets  │──────TCP────────────►│  │  DEALER Sockets  │  │
│  │  (send msgs)     │  │                   │  │  (send msgs)     │  │
│  └──────────────────┘  │                   │  └──────────────────┘  │
└────────────────────────┘                   └────────────────────────┘
```

### 2.2 Socket 初始化

**文件位置**：[splitwise_connector.py#L68-L84](../fastdeploy/splitwise/splitwise_connector.py#L68-L84)

```python
def _init_network(self):
    """初始化 ZMQ 网络"""
    # ROUTER Socket：用于接收消息
    self.router_socket = self.zmq_ctx.socket(zmq.ROUTER)
    self.router_socket.setsockopt(zmq.LINGER, 0)           # 关闭时不等待
    self.router_socket.setsockopt(zmq.SNDHWM, 1000)        # 发送高水位
    self.router_socket.setsockopt(zmq.ROUTER_MANDATORY, 1) # 强制路由
    
    # 绑定到 PD 通信端口
    self.router_socket.bind(f"tcp://*:{self.cfg.cache_config.local_pd_comm_port}")
    
    # 设置 Poller 用于非阻塞接收
    self.poller = zmq.Poller()
    self.poller.register(self.router_socket, zmq.POLLIN)
    
    # DEALER Sockets：用于发送消息（按需创建）
    self.push_sockets = {}
```

### 2.3 DEALER Socket 创建

**文件位置**：[splitwise_connector.py#L106-L135](../fastdeploy/splitwise/splitwise_connector.py#L106-L135)

```python
def _get_push_socket(self, addr):
    """获取或创建 DEALER socket"""
    if addr in self.push_sockets:
        sock = self.push_sockets[addr]
        if not sock.closed:
            return sock

    try:
        sock = self.zmq_ctx.socket(zmq.DEALER)
        
        # 连接参数配置
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDHWM, 1000)
        sock.setsockopt(zmq.RECONNECT_IVL, 1000)      # 重连间隔 1s
        sock.setsockopt(zmq.RECONNECT_IVL_MAX, 5000)  # 最大重连间隔 5s
        
        # TCP 保活
        sock.setsockopt(zmq.TCP_KEEPALIVE, 1)
        sock.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 60)
        sock.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 10)
        
        sock.connect(f"tcp://{addr}")
        self.push_sockets[addr] = sock
        return sock
    except zmq.ZMQError as e:
        raise ConnectionError(f"Failed to connect to {addr}") from e
```

---

## 3. 消息类型与格式

### 3.1 消息类型

| 类型 | 方向 | 说明 |
|------|------|------|
| `"prefill"` | Prefill → Decode | 发送 splitwise 任务请求资源分配 |
| `"decode"` | Prefill → Decode | 发送第一个 token |
| `"cache_sync"` | Decode → Prefill | 资源分配结果确认 |

### 3.2 消息序列化

**文件位置**：[splitwise_connector.py#L296-L320](../fastdeploy/splitwise/splitwise_connector.py#L296-L320)

```python
def _serialize_message(self, msg_type: str, payload) -> bytes:
    """序列化消息"""
    # 将 Request/RequestOutput 转换为字典
    if msg_type == "decode" or msg_type == "prefill":
        payload = [output.to_dict() for output in payload]

    # 准备数据
    data = {"type": msg_type, "payload": payload}

    # 使用 pickle protocol 5 支持大数组的高效传输
    buffers = []
    main_bytes = pickle.dumps(data, protocol=5, buffer_callback=buffers.append)
    
    # 返回格式: [main_bytes, buffer1, buffer2, ...]
    # main_bytes 包含序列化结构
    # buffers 包含提取出的大数组数据
    return [main_bytes] + buffers
```

### 3.3 消息反序列化

**文件位置**：[splitwise_connector.py#L322-L336](../fastdeploy/splitwise/splitwise_connector.py#L322-L336)

```python
def _deserialize_message(self, frames: List[bytes]):
    """反序列化消息"""
    # frames[0]: Identity frame (发送方地址)
    # frames[1]: Main pickled data
    # frames[2:]: Out-of-band buffers (numpy arrays)
    
    if len(frames) < 2:
        raise ValueError(f"Received frames too short")

    main_bytes = frames[1]
    buffers = frames[2:]

    # 恢复数据，pickle 自动将 buffers 填充回 numpy arrays
    message = pickle.loads(main_bytes, buffers=buffers)
    return message["type"], message["payload"]
```

---

## 4. 消息发送流程

### 4.1 发送 Splitwise 任务（Prefill → Decode）

**文件位置**：[splitwise_connector.py#L172-L189](../fastdeploy/splitwise/splitwise_connector.py#L172-L189)

```python
def send_splitwise_tasks(self, tasks: List[Request], current_id):
    """
    Prefill 发送 splitwise 任务到 Decode，请求资源分配
    """
    for task in tasks:
        if task.disaggregate_info is None:
            continue

        # 记录请求状态
        self.current_request_ids[task.request_id] = "init"
        
        # 设置角色为 decode
        task.disaggregate_info["role"] = "decode"
        
        # 构建目标地址
        addr = f"{task.disaggregate_info['decode_ip']}:{task.disaggregate_info['decode_connector_port']}"
        
        # 发送 "prefill" 类型消息
        self._send_message(addr, "prefill", [task])
        
        # 恢复角色
        task.disaggregate_info["role"] = "prefill"
```

### 4.2 发送 Cache 信息到 Prefill（Decode → Prefill）

**文件位置**：[splitwise_connector.py#L260-L290](../fastdeploy/splitwise/splitwise_connector.py#L260-L290)

```python
def send_cache_info_to_prefill(self, tasks: List[Request]):
    """
    Decode 发送资源分配结果到 Prefill
    """
    cache_info = dict()
    for task in tasks:
        dsg_info = task.disaggregate_info
        if dsg_info is None:
            continue

        if task.get("error_msg", None) is not None:
            # 资源分配失败
            info = {
                "request_id": task.request_id,
                "error_msg": task.get("error_msg"),
            }
        else:
            # 资源分配成功，返回 block 表
            addr = f"{dsg_info['prefill_ip']}:{dsg_info['prefill_connector_port']}"
            info = {
                "request_id": task.request_id,
                "dest_block_ids": dsg_info["block_tables"],  # Decode 分配的 block IDs
            }
            if addr not in cache_info:
                cache_info[addr] = []
            cache_info[addr].append(info)

    # 发送 "cache_sync" 类型消息
    for addr, info in cache_info.items():
        self._send_message(addr, "cache_sync", info)
```

### 4.3 发送第一个 Token（Prefill → Decode）

**文件位置**：[splitwise_connector.py#L191-L205](../fastdeploy/splitwise/splitwise_connector.py#L191-L205)

```python
def send_first_token(self, prefill_msg, tasks_list):
    """
    Prefill 发送第一个 token 到 Decode
    """
    if not isinstance(tasks_list, list):
        tasks_list = [tasks_list]

    addr = f"{prefill_msg['decode_ip']}:{prefill_msg['decode_connector_port']}"
    
    # 发送 "decode" 类型消息
    self._send_message(addr, "decode", tasks_list)
```

---

## 5. 消息接收与处理

### 5.1 接收循环

**文件位置**：[splitwise_connector.py#L86-L104](../fastdeploy/splitwise/splitwise_connector.py#L86-L104)

```python
def start_receiver(self):
    """消息接收线程（持续运行）"""
    while True:
        try:
            # 非阻塞检查消息（100ms 超时）
            socks = dict(self.poller.poll(100))
            if not socks:
                continue
            
            # 接收消息帧
            frames = self.router_socket.recv_multipart()
            
            # 异步处理消息（使用线程池）
            self.io_executor.submit(self._process_message, frames)
            time.sleep(0.001)
        except Exception as e:
            self.logger.error(f"Receiver error: {e}")
            time.sleep(1)
```

### 5.2 消息分发处理

**文件位置**：[splitwise_connector.py#L337-L365](../fastdeploy/splitwise/splitwise_connector.py#L337-L365)

```python
def _process_message(self, frames: List[bytes]):
    """处理接收到的消息"""
    try:
        msg_type, payload = self._deserialize_message(frames)
        
        if msg_type == "prefill":
            # Decode 收到 Prefill 的任务请求
            self._handle_prefill(payload)
            
        elif msg_type == "decode":
            # Decode 收到第一个 token
            self._handle_decode(payload)
            
        elif msg_type == "cache_sync":
            # Prefill 收到 Decode 的资源分配确认
            for task in payload:
                current_status = task.get("error_msg", "finished")
                self.current_request_ids[task["request_id"]] = current_status
                
                if current_status == "finished":
                    # 资源分配成功，通知 cache messager
                    self.engine_worker_queue.put_cache_info(payload)
    except Exception as e:
        self.logger.error(f"Message processing failed: {e}")
```

### 5.3 处理 Prefill 任务（Decode 端）

**文件位置**：[splitwise_connector.py#L367-L375](../fastdeploy/splitwise/splitwise_connector.py#L367-L375)

```python
def _handle_prefill(self, tasks):
    """Decode 处理来自 Prefill 的任务"""
    # 将字典转换为 Request 对象
    tasks_data = [Request.from_dict(task) for task in tasks]
    
    # 放入解聚合任务队列，等待 Decode 处理线程处理
    self.engine_worker_queue.put_disaggregated_tasks(("decode", tasks_data))
```

### 5.4 处理 Decode 任务（第一个 token）

**文件位置**：[splitwise_connector.py#L377-L385](../fastdeploy/splitwise/splitwise_connector.py#L377-L385)

```python
def _handle_decode(self, payload):
    """Decode 处理第一个 token"""
    tasks = []
    for task in payload:
        tasks.append(RequestOutput.from_dict(task))
    
    # 放入解聚合任务队列
    self.engine_worker_queue.put_disaggregated_tasks(("decode", tasks))
```

---

## 6. 资源确认机制

### 6.1 等待 Decode 确认

**文件位置**：[splitwise_connector.py#L207-L228](../fastdeploy/splitwise/splitwise_connector.py#L207-L228)

```python
def check_decode_allocated(self, task):
    """Prefill 等待 Decode 确认资源分配"""
    start_time = time.time()
    
    if task.disaggregate_info is None:
        return True, ""
    
    # 轮询等待状态变化
    while self.current_request_ids[task.request_id] == "init":
        time.sleep(0.001)
        
        # 超时检查
        if time.time() - start_time > envs.FD_PREFILL_WAIT_DECODE_RESOURCE_SECONDS:
            del self.current_request_ids[task.request_id]
            return False, "prefill waits for decode resource timeout"

    # 获取结果
    msg = self.current_request_ids[task.request_id]
    del self.current_request_ids[task.request_id]
    
    if msg == "finished":
        return True, ""
    else:
        return False, msg
```

### 6.2 状态流转

```
Prefill 端状态                     Decode 端处理
────────────────────────────────────────────────────────────────────
current_request_ids[req_id] = "init"
        │
        │  ──send_splitwise_tasks()──►
        │                             收到 "prefill" 消息
        │                             _handle_prefill()
        │                             放入 disaggregated_tasks 队列
        │                                      │
        │                             _decode_process_splitwise_requests()
        │                             preallocate_resource_in_d()
        │                                      │
        │                             ┌─── 成功 ───┐
        │                             │           │
        │  ◄─"cache_sync" (finished)──┘           │
        │                                         │
        │  ◄─"cache_sync" (error_msg)─────────────┘ 失败
        │
current_request_ids[req_id] = "finished" / "error_msg"
        │
check_decode_allocated() 返回
```

---

## 7. KV Cache 传输

### 7.1 Cache 信息发送（Prefill）

**文件位置**：[splitwise_connector.py#L230-L258](../fastdeploy/splitwise/splitwise_connector.py#L230-L258)

```python
def send_cache_info_to_messager(self, tasks: List[Request], current_id):
    """
    Prefill 发送 KV Cache 信息到 Cache Messager
    """
    cache_info = []
    for task in tasks:
        dsg_info = task.disaggregate_info
        if dsg_info is None:
            continue

        info = {
            "request_id": task.request_id,
            "src_block_ids": task.block_tables,      # Prefill 端 block IDs
            "current_id": task.idx,
            "need_prefill_tokens": task.need_prefill_tokens,
        }
        info.update(dsg_info)  # 包含 decode 端信息
        cache_info.append(info)

    # 通过 EngineWorkerQueue 发送到 Cache Manager
    self.engine_worker_queue.put_cache_info(cache_info)
```

### 7.2 Cache Transfer Manager

**文件位置**：[cache_manager/cache_transfer_manager.py](../fastdeploy/cache_manager/cache_transfer_manager.py)

Cache Transfer Manager 是一个独立进程，负责：

```python
class CacheTransferManager:
    def __init__(self, args):
        # GPU 缓存张量
        self.gpu_cache_kvs = {}
        self.gpu_cache_k_tensors = []
        self.gpu_cache_v_tensors = []
        
        # 传输任务队列
        self.transfer_task_queue = queue.Queue()
        self.transfer_done_queue = queue.Queue()
        
        # 线程池
        self.swap_to_cpu_thread_pool = ThreadPoolExecutor(max_workers=1)
        self.swap_to_gpu_thread_pool = ThreadPoolExecutor(max_workers=1)
```

### 7.3 IPC 传输（同节点）

当 Prefill 和 Decode 在同一节点时，使用共享内存传输：

```python
# 共享内存命名规则
key_name = f"key_caches_{layer_idx}_rank{rank}.device{device}"
val_name = f"value_caches_{layer_idx}_rank{rank}.device{device}"

# 使用 set_data_ipc 共享 GPU 内存
set_data_ipc(key_cache_tensor, key_name)
set_data_ipc(value_cache_tensor, val_name)
```

### 7.4 RDMA 传输（跨节点）

当 Prefill 和 Decode 在不同节点时，使用 RDMA 传输：

```python
# RDMA 端口配置
rdma_port = args.rdma_port

# 使用 MooncakeStore 或其他 RDMA 后端
if args.kvcache_storage_backend == "mooncake":
    self.storage_backend = MooncakeStore(tp_rank=self.rank)
```

---

## 8. 通信时序图

### 8.1 完整 PD 通信时序

```
时间线 ───────────────────────────────────────────────────────────────────────────►

Prefill                    Decode                    Cache Manager
EngineService              EngineService             (Prefill & Decode)
    │                          │                          │
    │ 1. preallocate_resource_in_p()                      │
    │    分配 Prefill 端 blocks                            │
    │                          │                          │
    │ 2. send_splitwise_tasks()│                          │
    │    ─────ZMQ:"prefill"────►│                          │
    │                          │                          │
    │                          │ 3. _handle_prefill()      │
    │                          │    put_disaggregated_tasks()
    │                          │                          │
    │                          │ 4. preallocate_resource_in_d()
    │                          │    分配 Decode 端 blocks   │
    │                          │                          │
    │◄───ZMQ:"cache_sync"──────│ 5. send_cache_info_to_prefill()
    │    (含 dest_block_ids)   │                          │
    │                          │                          │
    │ 6. check_decode_allocated()                         │
    │    确认成功               │                          │
    │                          │                          │
    │ 7. send_cache_info_to_messager()                    │
    │    ─────EngineWorkerQueue──────────────────────────►│
    │                          │                          │ 8. 接收 cache 任务
    │                          │                          │
    │══════════════════════════════KV Cache 传输══════════►│
    │                          │                          │
    │ 9. 执行 Prefill 推理                                 │
    │                          │                          │
    │ 10. send_first_token()   │                          │
    │    ─────ZMQ:"decode"─────►│                          │
    │                          │                          │
    │                          │ 11. _handle_decode()      │
    │                          │     add_prefilled_request()
    │                          │                          │
    │                          │ 12. 开始 Decode 生成      │
    │                          │                          │
```

### 8.2 错误处理时序

```
Prefill                    Decode
    │                          │
    │ send_splitwise_tasks()   │
    │ ──────────────────────►  │
    │                          │ preallocate_resource_in_d() 失败
    │                          │ (资源不足)
    │                          │
    │◄─ZMQ:"cache_sync"────────│ error_msg = "Not enough resources"
    │  (含 error_msg)          │
    │                          │
    │ check_decode_allocated()  │
    │ 返回 (False, error_msg)  │
    │                          │
    │ 向调度器返回错误响应       │
    │                          │
```

---

## 9. 超时与重试

### 9.1 超时配置

**环境变量**：
```bash
# Prefill 等待 Decode 资源分配的超时时间（秒）
FD_PREFILL_WAIT_DECODE_RESOURCE_SECONDS=30  # 默认值
```

### 9.2 重试机制

**文件位置**：[common_engine.py#L815-L830](../fastdeploy/engine/common_engine.py#L815-L830)

```python
if envs.PREFILL_CONTINUOUS_REQUEST_DECODE_RESOURCES:
    for task in tasks:
        while True:
            # 发送任务
            self.split_connector.send_splitwise_tasks([task], task.idx)
            
            # 等待确认
            status, msg = self.split_connector.check_decode_allocated(task)
            
            if not status:
                # 失败，重试
                self.llm_logger.error(f"D failed to allocate resource, try again.")
                time.sleep(0.05)
            else:
                # 成功，继续
                break
```

---

## 10. 关键配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--pd-comm-port` | 自动分配 | PD 通信端口（ZMQ） |
| `--rdma-comm-ports` | 无 | RDMA 通信端口列表 |
| `FD_PREFILL_WAIT_DECODE_RESOURCE_SECONDS` | 30 | Prefill 等待超时 |
| `zmq.SNDHWM` | 1000 | ZMQ 发送高水位 |
| `zmq.RECONNECT_IVL` | 1000ms | ZMQ 重连间隔 |
| `zmq.RECONNECT_IVL_MAX` | 5000ms | ZMQ 最大重连间隔 |
