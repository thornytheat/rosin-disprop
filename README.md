> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 松脂歧化搅拌槽脱氢枞酸收得量微批梯度累积与批不变系统 (`rosin_disprop`)

面向松脂歧化反应搅拌槽多批次在线建模的纯 Python 3.11 标准库工程。系统围绕搅拌槽投料记录（酸值、软化点、钯炭投料比、原始枞酸比、搅拌转速）与脱氢枞酸收得量标签，提供微批梯度累积、跨分片确定性归约、离群槽片隔离、迟到化验单撤回与持久化版本回滚，保证逐条、微批、合批、乱序、多分片加填充五种执行形态的数值等价。

## 本地运行与测试

本工程仅使用 Python 3.11 标准库，无需安装任何第三方依赖，可直接在本地执行单元测试、命令行诊断与 HTTP 服务：

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若本地已安装 pytest，也可直接执行
pytest -q

# 运行完整歧化批次演示流程（输出结构化 JSON 诊断指标）
PYTHONPATH=src python3 -m rosin_disprop.cli demo

# 运行线性吞吐与内存占用基准测试
PYTHONPATH=src python3 -m rosin_disprop.cli bench --items 1000 --batch-size 32

# 运行五态批不变等价回放与规则版本回滚隔离验证
PYTHONPATH=src python3 -m rosin_disprop.cli fault-replay

# 启动本地 HTTP 接口服务（默认端口 18601）
PYTHONPATH=src python3 -m rosin_disprop.cli serve --host 127.0.0.1 --port 18601
```

## 模块架构与数据流

工程采用严格单向依赖的分层子包设计，模块间仅通过公开契约与服务入口通信：

1. `kettle_feed`：搅拌槽多批次进料切批、半开反应时段截断 `[start, end)`、规范排序分片与空槽填充掩码标记。
2. `resin_scale`：酸值/软化点偏移稳健归一化、钯炭与枞酸比对数域钳制缩放、仪器故障哨兵隔离、零方差保护及填充槽零贡献对齐。
3. `agitator_sum`：基于规范票据键排序与高精度树形补偿累加的多分片梯度确定性归约，消除切批边界、乱序与空槽填充引入的浮点漂移。
4. `catalyst_step`：跨微批严格加权梯度累积、全局 L2 范数统一裁剪、催化活性指数衰减学习率调度与规则版本绑定防混算。
5. `acid_arbiter`：批间脱氢枞酸收得量偏差判定、离群搅拌槽降权隔离入库、迟到化验单精准扣减撤回与已回滚规则拦截。
6. `vat_checkpoint`：基于 SQLite WAL 的反应槽检查点与工艺规则版本库，提供幂等提交去重与乐观锁版本并发保护。
7. `rosin_verify`：端到端账实一致性核对、五态等价回放验证与线性扩展吞吐/内存基准。

详细架构说明见 `docs/DESIGN.md`，数值契约与接口规范见 `docs/SPEC.md`。

## HTTP 接口说明

本地启动服务后，可通过以下端点完成批次提交、检查点查询、规则回滚与账实对账：

- `GET /healthz`：服务探活与当前活跃规则版本检查。
- `GET /routes`：返回全部已注册业务端点清单。
- `POST /api/vats/submit`：提交一批搅拌槽记录与幂等键，执行缩放、归约、仲裁与检查点推进。
- `GET /api/vats/checkpoints`：查询当前反应槽模型检查点、修订号、活跃规则版本与隔离记录摘要。
- `POST /api/vats/rules/rollback`：将当前工艺规则原子回滚到指定历史版本，隔离过期批次。
- `GET /api/vats/reconcile`：核对检查点累计权重与提交台账、撤回台账的差值一致性。

## 容器化部署（可选）

如需在隔离容器中启动 HTTP 服务，可使用项目根目录附带的容器编排文件：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18601/healthz
docker compose down --remove-orphans
```
