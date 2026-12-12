# 技术规格说明书 (`rosin_disprop`)

## 1. 核心业务实体规格

### 1.1 `VatChargeRecord`（搅拌槽进料与化验记录）
| 字段名 | 类型 | 说明与正常物理范围 |
| --- | --- | --- |
| `batch_ticket` | `str` | 唯一化验票据号（规范排序主键） |
| `vat_code` | `str` | 搅拌槽编号（如 `VAT-A1`、`VAT-B2`） |
| `assay_ts` | `int` | 化验采样 Unix 秒级时间戳 |
| `acid_number` | `float` | 松脂酸值（mg KOH/g，常见 150.0–185.0；`-999.0` 为仪表故障哨兵） |
| `softening_c` | `float` | 环球法软化点（°C，常见 65.0–92.0；`-999.0` 为仪表故障哨兵） |
| `pd_carbon_pct` | `float` | 钯炭催化剂投料占比（wt%，常见 0.02–0.20） |
| `abietic_ratio` | `float` | 进料原始枞酸占比（0.05–0.70） |
| `stirrer_rpm` | `float` | 搅拌桨转速（rpm，常见 60.0–280.0） |
| `dehydro_yield` | `float` | 实测脱氢枞酸收得量比例（0.20–0.90） |
| `sample_weight` | `float` | 本批投料质量权重（吨，须 `>= 0.0`） |

### 1.2 `RuleVersionSpec`（工艺规则版本）
- `version_id`: 唯一版本标识（如 `rule-v1`、`rule-v2`）。
- `status`: `active` | `rolled_back` | `archived`。
- `acid_scale_factor`: 酸值归一化缩放系数（默认 `1.0`）。
- `catalyst_floor`: 催化剂与枞酸比对数域安全下界（默认 `1e-5`）。
- `max_grad_norm`: 全局梯度 L2 裁剪阈值（默认 `2.0`）。
- `yield_deviation_limit`: 批间收得量绝对偏差上限（默认 `0.18`）。

## 2. 数值对齐与不变量规格

1. **窗口截断不变量**：对于窗口 `[start_ts, end_ts)`，满足 `start_ts <= record.assay_ts < end_ts` 的记录才被纳入批次框架；边界外记录计数记录在 `dropped_out_of_window`。
2. **填充零贡献不变量**：向任意微批插入 `K` 个空槽填充位后，`active_count`、`total_active_weight`、各维缩放统计量及归约后平均梯度向量必须保持不变（最大偏差 `<= 1e-12`）。
3. **哨兵与零方差安全**：遇到 `-999.0`、`-9999.0`、`NaN`、`Inf` 或零方差常量列时，系统不得产生 `NaN`/`Inf` 或除零异常，故障分量自动屏蔽为零贡献。
4. **五态批不变等价**：针对同一批记录，执行以下五种运行模式后，最终归一化梯度向量与步进后权重向量的最大分量差均须满足 `<= 1e-12`：
   - 模式 1 (`single_item`)：逐条流式累积。
   - 模式 2 (`micro_batch`)：不均匀微批（含尾批）累积。
   - 模式 3 (`full_batch`)：单次合批计算。
   - 模式 4 (`shuffled`)：伪随机打乱输入顺序后切批。
   - 模式 5 (`sharded_padded`)：按槽分片并补齐空槽填充后跨分片归约。
5. **版本隔离与并发安全**：
   - 规则从 `v2` 回滚至 `v1` 后，携带 `v2` 标记的延迟归约批次在梯度累积与仲裁阶段均被拒绝，且不得修改 `v1` 检查点。
   - 相同 `idempotency_key` 重复提交时返回原提交记录且标记 `was_duplicate=True`，检查点修订号与累计权重保持不变。
   - 使用过期 `expected_revision` 推进检查点时抛出 `OptimisticLockError`。
6. **复杂度约束**：批处理吞吐随样本量呈线性 `O(N)` 扩展，内存峰值无二次增长。

## 3. CLI 命令规格

| 命令 | 参数 | 输出 JSON 关键字段 |
| --- | --- | --- |
| `python3 -m rosin_disprop.cli demo` | 无 | `active_rule_version`, `checkpoint_revision`, `active_count`, `quarantined_count`, `max_yield_deviation`, `reconcile_ok`, `canonical_digest` |
| `python3 -m rosin_disprop.cli bench` | `--items N --batch-size B` | `items`, `batch_size`, `elapsed_ms`, `throughput_items_per_sec`, `p95_batch_ms`, `tracemalloc_peak_kb`, `linear_scaling_ratio` |
| `python3 -m rosin_disprop.cli fault-replay` | 无 | `all_modes_aligned`, `max_grad_drift`, `max_weight_drift`, `version_isolation_passed`, `modes` |
| `python3 -m rosin_disprop.cli serve` | `--host H --port P` | 启动 `ThreadingHTTPServer` 监听指定地址与端口 |

## 4. HTTP API 规格

- `GET /healthz` -> `200 OK`: `{"status": "ok", "service": "rosin_disprop", "active_rule_version": "..."}`
- `GET /routes` -> `200 OK`: `{"routes": ["GET /healthz", "GET /routes", "POST /api/vats/submit", "GET /api/vats/checkpoints", "POST /api/vats/rules/rollback", "GET /api/vats/reconcile"]}`
- `POST /api/vats/submit`:
  - 请求体：`{"idempotency_key": "...", "rule_version": "...", "records": [...], "micro_batch_size": 4}`
  - 响应体：`200 OK` 含 `checkpoint_revision`, `was_duplicate`, `active_count`, `quarantined_shards`, `canonical_digest`；版本不合法或参数错误返回 `400` / `409`。
- `GET /api/vats/checkpoints`:
  - 响应体：`200 OK` 含当前检查点权重、修订号、累计权重、活跃规则与隔离计数。
- `POST /api/vats/rules/rollback`:
  - 请求体：`{"target_version": "rule-v1"}`
  - 响应体：`200 OK` 含回滚后的活跃版本与原版本状态。
- `GET /api/vats/reconcile`:
  - 响应体：`200 OK` 含 `balanced`, `checkpoint_weight`, `ledger_net_weight`, `weight_diff`, `commit_count`, `retraction_count`。

## 5. 后续规划接口预留

- 预留 `POST /api/vats/retract` 作为独立化验单撤回入口（当前核心逻辑已在 `acid_arbiter` 与 `vat_checkpoint` 完整实现并纳入对账验证）。
- 预留多配方命名空间字段 `recipe_line` 以支持未来多牌号并行模型演进。
