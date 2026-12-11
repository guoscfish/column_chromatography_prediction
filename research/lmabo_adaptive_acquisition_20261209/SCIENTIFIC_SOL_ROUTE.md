# N-origin Scientific 的 Sol/max 出站与结算

新 Scientific 分叉使用 Tremend 的 `gpt-6.2-sol`、`max`、`key_01` 和 Responses SSE。冻结 A7/M2 Prompt 保持原文，已有 Astra/xhigh 轨迹按原模型身份保留。Sol/max 与 Astra/xhigh 的结果分别报告。Light 合成探针通过证明了短输入路由，Scientific 长上下文的完成与 B32 验收由实际回执判定。

`live_scientific.py` 只接受五个预定 seed 的 R3/R4、每节点一次 Scientific 首答及其绑定的定向修复。R3 请求按字节还原并核对冻结的 L429 staging 工件。R4 核对前次完成回执、checkpoint、同一 split、整批 32 个候选转入 observed，以及最近反馈 ID。两轮都核对封装、完整 Prompt、A7 packet 和 switch provenance 的散列。EIT 继续负责候选的逐点科学依据、M2 更新、定向修复和真实 B32 验收。

Mac 使用独立 0700 私密目录及 0600 本轮 scope，字段为 `scope: lmabo-scientific-sol-max-n-origin-v1`、`authorization_reference`、`pricing_evidence`、`expires_unix`、`max_spend_units`、`max_physical_attempts`、`credential_binding_sha256`、`journal_path_sha256`、`route_release_sha256`、`staging_release_sha256` 和 `pricing`。`pricing.fixed_per_physical_attempt_units` 是逐调用暂保额度，实际结算从同凭据网关日志取得。若有独立验证的完整 token 费率，则也支持四项费率字段。新调用累计上限是原规划 75.407360 减已验证合成探针实扣 0.0096，即 75.397760 网关单位。每次还须核对新鲜钱包余额。运行保留总体上限与用户 scope 中较低的额度。

```bash
for action in check dispatch reconcile; do
  /Users/fish/miniforge3/envs/fish/bin/python \
    -m research.lmabo_adaptive_acquisition_20261209.live_scientific "$action" \
    --scope "$LMABO_PRIVATE_SCIENCE_SCOPE" --journal "$LMABO_PRIVATE_SCIENCE_JOURNAL" \
    --route-release "$LMABO_LIGHT_ROUTE_RELEASE" --request "$LMABO_PRIVATE_REQUEST" || break
done
```

`check` 走离线验证。`dispatch` 持久化物理保留、原始 SSE 终态及回复；对正常完成的调用发布可给 EIT 的 `provider_reply.json`。`reconcile` 只对同钥日志按物理请求 ID 和模型精确匹配。首次日志尚未入账时可重复运行 `reconcile`，它只使用 GET。未对账的调用先阻塞后续派发，实扣高于暂保额度时停止。每节点首答和定向修复合计最多一次传输恢复；已有持久完整回复直接恢复，流中断仅在已有可核验的原物理回执及扣款证据后才可重发相同包。网关费用估算、物理尝试及训练验收按各自回执记录。
