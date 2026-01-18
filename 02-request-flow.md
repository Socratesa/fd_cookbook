# V1 PD 分离请求数据流详解

本文档详细分析一个请求从客户端发出到最终响应返回的完整数据流。

---

## 1. 数据流概览

```
┌─────────┐    HTTP     ┌──────────┐   HTTP+disaggregate_info   ┌─────────────────┐
│ Client  │ ──────────► │  Router  │ ──────────────────────────►│ Prefill Instance│
└─────────┘             └──────────┘                            └─────────────────┘
                              │                                         │
                              │                                         │ ZMQ: send_splitwise_tasks
                              │                                         ▼
                              │   HTTP+disaggregate_info   ┌─────────────────┐
                              └──────────────────────────► │ Decode Instance │
                                                           └─────────────────┘
                                                                    │
                                            ◄───────────────────────┘
                                             HTTP Streaming Response
```

---

## 2. 阶段一：Client → Router

### 2.1 请求入口

客户端向 Router 发送标准 OpenAI 格式请求：

```bash
curl -X POST "http://0.0.0.0:${ROUTER_PORT}/v1/chat/completions" \
-H "Content-Type: application/json" \
-d '{
  "messages": [{"role": "user", "content": "hello"}],
  "max_tokens": 100,
  "stream": false
}'
```

### 2.2 Router 处理入口

**文件位置**：[router.py#L330-L332](../fastdeploy/router/router.py#L330-L332)

```python
@app.post("/v1/chat/completions")
async def create_chat_completion(request_data: dict):
    return await app.state.router.handle_request(request_data, "v1/chat/completions")
```

### 2.3 Router 请求处理流程

**文件位置**：[router.py#L148-L154](../fastdeploy/router/router.py#L148-L154)

```python
async def handle_request(self, request_data: dict, endpoint_name: str):
    if self.splitwise:
        return await self.handle_splitwise_request(request_data, endpoint_name)
    else:
        return await self.handle_mixed_request(request_data, endpoint_name)
```

在 `--splitwise` 模式下，进入 `handle_splitwise_request` 方法。

---

## 3. 阶段二：Router 构建 disaggregate_info

### 3.1 选择 P/D 实例对

**文件位置**：[router.py#L129-L138](../fastdeploy/router/router.py#L129-L138)

```python
async def select_pd(self):
    """Select one prefill and one decode server"""
    async with self.lock:
        if not self.prefill_servers:
            raise RuntimeError("No prefill servers available")
        if not self.decode_servers:
            raise RuntimeError("No decode servers available")
        pidx = random.randint(0, len(self.prefill_servers) - 1)
        didx = random.randint(0, len(self.decode_servers) - 1)
        return self.prefill_servers[pidx], self.decode_servers[didx]
```

**调度策略**：当前采用随机选择策略，从可用的 Prefill 和 Decode 实例列表中各随机选择一个。

### 3.2 构建 disaggregate_info

**文件位置**：[router.py#L162-L207](../fastdeploy/router/router.py#L162-L207)

```python
async def handle_splitwise_request(self, request_data: dict, endpoint_name: str):
    logger.debug(f"Received request: {request_data}")
    prefill_server, decode_server = await self.select_pd()
    
    # 检查 TP 大小兼容性
    if prefill_server.tp_size != decode_server.tp_size and decode_server.tp_size != 1:
        raise HTTPException(
            status_code=400,
            detail="The tp_size of prefill and decode should be equal or the tp_size of decode is 1",
        )

    # 决定传输协议：IPC 或 RDMA
    is_same_node = prefill_server.host_ip == decode_server.host_ip
    is_support_ipc = "ipc" in prefill_server.transfer_protocol and "ipc" in decode_server.transfer_protocol
    is_same_tp_size = prefill_server.tp_size == decode_server.tp_size
    use_ipc = is_same_node and is_support_ipc and is_same_tp_size

    # 构建 disaggregate_info - PD 分离的关键信息
    disaggregate_info = {
        "prefill_ip": prefill_server.host_ip,           # Prefill 实例 IP
        "decode_ip": decode_server.host_ip,             # Decode 实例 IP
        "prefill_connector_port": prefill_server.connector_port,  # Prefill ZMQ 端口
        "decode_connector_port": decode_server.connector_port,    # Decode ZMQ 端口
        "decode_device_ids": decode_server.device_ids,  # Decode GPU 设备 ID
        "decode_rdma_ports": decode_server.rdma_ports,  # Decode RDMA 端口
        "transfer_protocol": "ipc" if use_ipc else "rdma",  # 传输协议
        "decode_tp_size": decode_server.tp_size,        # Decode 张量并行大小
    }

    # 修改请求，添加 disaggregate_info
    modified_request = request_data.copy()
    modified_request["disaggregate_info"] = disaggregate_info
    if "request_id" not in modified_request:
        modified_request["request_id"] = str(uuid4())
```

### 3.3 传输协议选择逻辑

| 条件 | 协议 |
|------|------|
| 同节点 + 支持 IPC + 相同 TP 大小 | IPC（共享内存，延迟低） |
| 其他情况 | RDMA（跨节点高速传输） |

---

## 4. 阶段三：Router 并行转发请求

### 4.1 并行发送到 P/D 实例

**文件位置**：[router.py#L209-L220](../fastdeploy/router/router.py#L209-L220)

```python
async def _generate(self, modified_request, urls, return_result_url_index=-1, endpoint="v1/chat/completions"):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
        # 并行发送请求到所有 URL（Prefill 和 Decode）
        tasks = [session.post(f"{url}/{endpoint}", json=modified_request) for url in urls]
        results = await asyncio.gather(*tasks)
        # 返回最后一个（Decode）的结果
        ret_json = await results[return_result_url_index].json()
        return ORJSONResponse(content=ret_json, status_code=results[return_result_url_index].status)
```

**关键点**：
- `urls = [prefill_server.url(), decode_server.url()]`
- 使用 `asyncio.gather` **并行**发送请求到 Prefill 和 Decode
- `return_result_url_index=-1` 表示返回最后一个结果（即 Decode 的响应）

### 4.2 流式响应处理

**文件位置**：[router.py#L222-L236](../fastdeploy/router/router.py#L222-L236)

```python
async def _generate_stream(self, modified_request, urls, return_result_url_index=-1, endpoint="v1/chat/completions"):
    async def stream_results():
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
            tasks = [session.post(f"{url}/{endpoint}", json=modified_request) for url in urls]
            results = await asyncio.gather(*tasks)

            AIOHTTP_STREAM_READ_CHUNK_SIZE = 1024 * 64
            async for chunk in results[return_result_url_index].content.iter_chunked(
                AIOHTTP_STREAM_READ_CHUNK_SIZE
            ):
                yield chunk

    return StreamingResponse(stream_results(), media_type="text/event-stream")
```

---

## 5. 阶段四：Prefill Instance 处理

### 5.1 API Server 接收请求

**文件位置**：`fastdeploy/entrypoints/openai/api_server.py`

Prefill 实例的 API Server 收到带有 `disaggregate_info` 的请求后：

1. 解析请求并创建 `Request` 对象
2. 将 `disaggregate_info` 附加到 `Request` 对象
3. 提交到调度器队列

### 5.2 EngineService 调度处理

**文件位置**：[common_engine.py#L750-L870](../fastdeploy/engine/common_engine.py#L750-L870)

```python
def _schedule_request_to_worker_v1(self):
    """调度循环（V1 KVCache Scheduler）"""
    
    def _fetch_request():
        # 从调度器获取待处理请求
        tasks = self.scheduler.get_requests(
            available_blocks=available_blocks,
            block_size=self.cfg.cache_config.block_size,
            max_num_batched_tokens=max_num_batched_tokens,
            batch=num_prefill_batch,
        )
        
        if self.cfg.scheduler_config.splitwise_role == "prefill":
            for task in tasks:
                # 1. 在 Prefill 端预分配 KV Cache 资源
                while not self.resource_manager.preallocate_resource_in_p(task):
                    time.sleep(0.005)
                
                # 2. 发送任务到 Decode，请求其分配资源
                task.metrics.ask_decode_resource_start_time = time.time()
                self.split_connector.send_splitwise_tasks([task], task.idx)
                
                # 3. 等待 Decode 确认资源分配
                status, msg = self.split_connector.check_decode_allocated(task)
            
            # 4. 发送 KV Cache 信息到 Cache Messager
            self.split_connector.send_cache_info_to_messager(tasks, 0)
```

### 5.3 SplitwiseConnector 发送任务到 Decode

**文件位置**：[splitwise_connector.py#L172-L189](../fastdeploy/splitwise/splitwise_connector.py#L172-L189)

```python
def send_splitwise_tasks(self, tasks: List[Request], current_id):
    """
    Prefill 发送 splitwise 任务到 Decode
    """
    for task in tasks:
        if task.disaggregate_info is None:
            continue

        self.current_request_ids[task.request_id] = "init"
        task.disaggregate_info["role"] = "decode"
        
        # 目标地址：Decode 实例的 ZMQ 端口
        addr = f"{task.disaggregate_info['decode_ip']}:{task.disaggregate_info['decode_connector_port']}"
        
        # 通过 ZMQ 发送消息
        self._send_message(addr, "prefill", [task])
        
        task.disaggregate_info["role"] = "prefill"
```

---

## 6. 阶段五：Decode Instance 处理

### 6.1 接收 Prefill 任务

**文件位置**：[splitwise_connector.py#L337-L350](../fastdeploy/splitwise/splitwise_connector.py#L337-L350)

```python
def _process_message(self, frames: List[bytes]):
    """处理接收到的 ZMQ 消息"""
    msg_type, payload = self._deserialize_message(frames)
    
    if msg_type == "prefill":
        self._handle_prefill(payload)  # Decode 收到 Prefill 任务
    elif msg_type == "decode":
        self._handle_decode(payload)   # 收到 Decode 结果
    elif msg_type == "cache_sync":
        # 同步 cache 状态
        ...

def _handle_prefill(self, tasks):
    """处理来自 Prefill 的任务"""
    tasks_data = [Request.from_dict(task) for task in tasks]
    # 放入解聚合任务队列
    self.engine_worker_queue.put_disaggregated_tasks(("decode", tasks_data))
```

### 6.2 Decode 端资源分配

**文件位置**：[common_engine.py#L1224-L1347](../fastdeploy/engine/common_engine.py#L1224-L1347)

```python
def _decode_process_splitwise_requests(self):
    allocate_resource_requests: list[Request] = []
    prefilled_request_outputs: list[RequestOutput] = []

    def _fetch_requests():
        """从队列获取：1. 资源申请请求；2. Prefill 完成的计算结果"""
        items = self.engine_worker_queue.get_disaggregated_tasks()
        for _, tasks in items:
            if isinstance(tasks[0], Request):
                allocate_resource_requests.extend(tasks)
            elif isinstance(tasks[0], RequestOutput):
                prefilled_request_outputs.extend(tasks)

    def _process_allocate_resource_requests():
        """第一阶段：资源握手。确认 Decode 节点有足够 KV Cache 空间并通知 Prefill"""
        processed_indices = []
        for idx, task in enumerate(allocate_resource_requests):
            if self.resource_manager.preallocate_resource_in_d(task):
                # 成功预留显存，通知 Prefill 可以开始计算并传送 KV Cache
                self.split_connector.send_cache_info_to_prefill([task])
                processed_indices.append(idx)
        
        # 移除已处理请求
        for idx in sorted(processed_indices, reverse=True):
            allocate_resource_requests.pop(idx)

    def _process_prefilled_requests():
      # 使用 nonlocal 修改外部函数中定义的缓冲区列表
      nonlocal prefilled_request_outputs
      
      ready_request_outputs = []     # 存放调度器已识别、可以开始生成的请求
      waiting_request_outputs = []   # 存放调度器还未同步、需要留到下次循环处理的请求
  
      # 1. 过滤：检查哪些请求可以进入 Decode 阶段
      for req_output in prefilled_request_outputs:
          if self.scheduler.has_request(req_output.request_id):
              ready_request_outputs.append(req_output)
          else:
              # API Server 还没把请求元数据同步给调度器，继续等待
              waiting_request_outputs.append(req_output)
  
      # 2. 更新缓冲区：只保留那些还在等待的请求
      prefilled_request_outputs = waiting_request_outputs
  
      # 3. 处理就绪的请求
      for req_output in ready_request_outputs:
          request_id = req_output.request_id
  
          # 分支 A: 如果 Prefill 出错或已生成结束符，直接回收资源并结束
          if req_output.error_code != 200 or self._is_eos(req_output):
              self.resource_manager.pre_recycle_resource(request_id)
              self.scheduler.put_results([req_output])
              continue

          # 分支 B: 正常接管，开始自回归生成
          self.token_processor.tokens_counter[request_id] = 1 # 初始化 Token 计数
          self.scheduler.put_results([req_output])            # 返回首字 (TTFT)
          self.resource_manager.add_prefilled_request(req_output) # 正式加入 Decode 循环

    def decode_loop():
        while self.running:
            _fetch_requests()
            _process_allocate_resource_requests()
            _process_prefilled_requests()
            time.sleep(0.001)

    threading.Thread(target=decode_loop, daemon=True).start()
```

---

## 7. 阶段六：KV Cache 传输

### 7.1 Prefill 发送 Cache 信息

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
            "src_block_ids": task.block_tables,  # KV Cache block 表
            "current_id": task.idx,
            "need_prefill_tokens": task.need_prefill_tokens,
        }
        info.update(dsg_info)
        cache_info.append(info)

    # 通过 engine_worker_queue 发送到 cache messager
    self.engine_worker_queue.put_cache_info(cache_info)
```

### 7.2 Cache Transfer Manager

**文件位置**：`fastdeploy/cache_manager/cache_transfer_manager.py`

Cache Transfer Manager 是一个独立进程，负责实际的 KV Cache 数据传输：

- **IPC 模式**：通过共享内存直接传输（同节点）
- **RDMA 模式**：通过 RDMA 网络传输（跨节点）

---

## 8. 阶段七：Decode 生成与响应

### 8.1 持续生成 Tokens

Decode 实例在接收到 KV Cache 后：

1. 进入自回归解码循环
2. 每步生成一个 token
3. TokenProcessor 处理生成结果
4. 通过 HTTP 响应返回给 Router

### 8.2 响应返回路径

```
Decode Instance
      │
      │ HTTP Response (stream 或 non-stream)
      ▼
   Router
      │
      │ HTTP Response
      ▼
   Client
```

---

## 9. 完整数据流时序

```
时间线 ─────────────────────────────────────────────────────────────────────────►

Client          Router              Prefill               Decode
   │               │                   │                     │
   │──HTTP POST──►│                   │                     │
   │               │                   │                     │
   │               │──HTTP+disagg───►│                     │
   │               │                   │                     │
   │               │──HTTP+disagg────────────────────────►│
   │               │                   │                     │
   │               │                   │──ZMQ:prefill────►│
   │               │                   │                     │
   │               │                   │◄─ZMQ:cache_sync──│
   │               │                   │                     │
   │               │                   │══KV Cache(IPC/RDMA)═►│
   │               │                   │                     │
   │               │                   │──ZMQ:decode─────►│
   │               │                   │                     │
   │               │                   │                     │──generate tokens
   │               │                   │                     │
   │               │◄─────────────────────HTTP Response────│
   │               │                   │                     │
   │◄──HTTP Resp──│                   │                     │
   │               │                   │                     │
```

---

## 10. 关键数据结构

### 10.1 disaggregate_info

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
    "role": "prefill",                     # 当前角色
    "block_tables": [[1,2,3], [4,5,6]],   # 已分配的 KV Cache block 表
}
```

### 10.2 Request 对象关键字段

```python
@dataclass
class Request:
    request_id: str                           # 请求 ID
    prompt_token_ids: list[int]               # prompt token IDs
    disaggregate_info: Optional[dict] = None  # PD 分离信息
    block_tables: list = []                   # KV Cache block 表
    num_computed_tokens: int = 0              # 已计算的 token 数
    task_type: RequestType = RequestType.PREFILL  # 任务类型
```
