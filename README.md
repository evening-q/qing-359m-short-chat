---
license: other
license_name: qing-359m-short-chat-weights-license-v0.1
license_link: https://huggingface.co/evening-q/qing-359m-short-chat/blob/main/LICENSE-WEIGHTS.md
language:
  - zh
tags:
  - chinese
  - from-scratch
  - 359m
  - short-dialogue
  - non-commercial
  - research-preview
library_name: pytorch
pipeline_tag: text-generation
---

# 情 · 359M 短对话模型 v0.1（研究预览）

**状态：非商用研究预览 · 2026-12-18。**
从零自训的 359M 中文语言模型（BPE32k）的 SFT 权重。**它只支持短对话/受控两轮事实问答，不是开放聊天模型，不能自由多轮对话。**

> 和本项目另一个发布版的关系：**[中文情绪编码器 / Probe v0.1](https://huggingface.co/evening-q/emotion-encoder-359m)** 是文本情绪分类 / 情绪编码器，不生成对话。**本仓库是对话模型（短对话）**；两者共享自训 359M 底座，不是同一个东西，也不是“情感器官”。

## 这里是什么

- 底座：自训 **359M** 中文语言模型 `E3_350m_3b`（EmoGPT，BPE32k，无开源底座、未换词表）。
- SFT：自建两轮事实题 + 授权去标识的简短聊天样本（训练数据不在本仓库发布）。
- 权重：`mt_v3_release.pt`（约 1.44GB，仅权重）。
- 输入格式：`<emo:neutral><int:0.7> 人：<你的话>｜情：<emo:neutral><int:0.7>`（由推理脚本组装）；输出短回复。

## 能做什么，不能做什么

**能做（有限）**：
- 短对话、简短安慰式回应；
- 受控两轮事实问答（如 H6 小测试）；
- 在指定情绪/强度条件下生成短句。

**不能做 / 不要宣称**：
- ❌ 开放聊天 / 自由多轮对话；
- ❌ 稳定跨轮记忆、回指；
- ❌ 稳定拒答未知问题（容易过度“我不知道”或乱补）；
- ❌ “情感器官”、陪伴/恋爱、心理诊断或治疗；
- ❌ 商用（除非另获书面许可）。

## 已有证据（不粉饰）

| 评测 | 结果 |
|---|---|
| H6 训练模板首句 / unknown 拒答 | 15/20，8/10 |
| b4 100（同风格）old_renqing / template_plus | 58/100，76/100 |
| 合成两轮留出 100 | 96/100 |
| F1–F10 平均首次退化（门槛 ≥3.5） | 2.43；开放聊天主线未成立 |
| F4 跨轮回指 | 严格 0/3（上下文含“猫”，非截断） |
| 12 条小型盲测（36 回答，人工） | 当前问题 17/36，接住历史 24/36，对象/事件错误 8/36，信息不足承认不知道 2/36，自然无明显重复 17/36 |

**结论：这是一版短对话研究权重，不是可以放出去的“自由聊天模型”。** 评测/局限详见 `MODEL_CARD.md`。

## 最小使用

```bash
pip install -r requirements.txt
python chat_infer.py --prompt "今天好累啊" --emotion neutral --intensity 0.7 --max-new 64 --seed 0
```

输出是短回复，不是聊天 API。需要 `configs/model_config.json` 与 `tokenizer/bpe32k.json`。

## 许可

- 本包**自有源码/文档**：Apache-2.0（见 `LICENSE`）。
- **模型权重** `mt_v3_release.pt`：`LICENSE-WEIGHTS.md`（非商业研究许可，禁止商用；再分发须附带本许可与声明）。商用/数据权利/下架联系：3176721439@qq.com。
- 基础预训练数据权利状态**未完全审计**；本发布是非商用研究预览，保留下架与更正权。详见 `DATA_NOTICE.md`。

## 另一个版本

| 版本 | 用途 | 主要产物 |
|---|---|---|
| **中文情绪编码器 / Probe v0.1** | 中文文本情绪分类/编码，**不生成对话** | 5 类主头；6 类 + intensity 仅实验项 |
| **情 · 359M 短对话模型 v0.1**（本页） | 短对话 / 受控 SFT，**不是开放聊天** | `mt_v3_release.pt` |

发布页：
- Hugging Face: https://huggingface.co/evening-q/qing-359m-short-chat
- ModelScope: https://modelscope.cn/models/eveningQ/qing-359m-short-chat
- GitHub: https://github.com/evening-q/qing-359m-short-chat
