# Light 控制器的 GPT-6.2 Sol/max 路由

`live_light.py` 用独立的 Mac 台账复用已有 Tremend Responses SSE 客户端。模型请求名和响应身份均为 `gpt-6.2-sol`，推理参数要求 `max` 回执，固定 `key_01`、OpenAI SDK 2.28.0 与 `store:false`。这一路由只对应整批策略控制器。Task D 的 Astra/xhigh 科学专家、A7 prompt、局部修复和跨策略恢复资格仍由各自的运行合同控制。

已封存的 Sol/max 路由记录有 7 次物理请求、2 次完整回复、5 次 SSE 错误、0 个通过科学验收并训练的 B32。7 条网关计量记录均能由未缓存输入 0.80 / 百万 token、输出 4.00 / 百万 token 复算到一个 quota tick 内。两条完整回复均为零缓存输入。缓存计价和当前费率需要本轮独立依据。 [Sol/max 归档](../../reports/purellm_a7_baseline_rerun_20261202/SPOOL_ARCHIVE.md)

## 首次合成请求

用独立的 0700 私密目录保存路由资格与原始回执。0600 授权文件使用下列字段。`credential_binding_sha256` 由现有 `provider_balance.qualified_credential_binding()` 产生，`journal_path_sha256` 等于 `light_state.digest(str(Path(journal).resolve()))`。收费单位沿用 Tremend provider currency units。历史费率可以帮助核对本轮报价，不能替代当前报价和有效授权。

| 字段 | 含义 |
|---|---|
| `scope`, `mode` | `lmabo-light-sol-max-v1`、`probe` |
| `authorization_reference`, `pricing_evidence` | 当轮授权与当前 Sol 费率证据 |
| `expires_unix`, `max_physical_attempts`, `max_spend_units` | 到期秒、固定一次物理尝试、总保留上限 |
| `credential_binding_sha256`, `journal_path_sha256` | 已授权凭据和本地台账路径绑定 |
| `tariff` | 包括 `uncached_input_per_million`、`cached_input_per_million`、`output_per_million`、`cache_creation_input_per_million` |

```bash
/Users/fish/miniforge3/envs/fish/bin/python -m research.lmabo_adaptive_acquisition_20261209.live_light probe \
  --scope "$LMABO_PRIVATE_SCOPE" --journal "$LMABO_PRIVATE_PROBE_JOURNAL"
```

探针使用固定虚构状态，依次验证新鲜同凭据余额、完整 SSE、准确模型和推理等级、有界 usage、控制器实际 schema 与证据值。上限 12,000 输入和 4,096 输出 token，预留用未缓存输入价加可能的 cache creation 和全额输出价。台账保存每次物理保留、上游 ID、usage 和收流状态。当前版本为整个工作清单保留每次完整预留额度，后续发起请求仍须实时验证余额。遇到可能已提交但缺乏完整终态的请求时保留原额度并中止派发。若已有原始完整响应，用原 attempt 恢复。独立 probe scope 一次物理请求用尽后自动拒绝再发。

## 实际 Light 请求

使用新 `mode: light` 范围和独立台账，额外绑定 `allowed_state_sha256` 数组及已通过探针的 `route_release_sha256`。`admit_live_state` 通过冻结分区清单与实际 split 字节检查各角色，`freeze_live` 调用该检查后只渲染允许的摘要及版本化提示。已准入训练、checkpoint、反馈、可选几何与科学状态须由试验运行器提供。验证和封存测试角色只用于拒绝明细。本轮合成探针及正式 Light 调用均以实际台账状态为准，mock 成功不构成在线资格。

```bash
python -m pytest -q research/lmabo_adaptive_acquisition_20261209/test_live_light.py
```
