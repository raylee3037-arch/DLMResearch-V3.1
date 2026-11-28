# 方案1 · 双文字画布（实验对照用）

**这份架构是实验对照用的，不是主线。** 每个角色各有一份离散思考稿和一份未发表的广播文字稿，供以后与方案3的连续私态比较。这里保留的是自然推理路径；私稿移植、评分和实验脚本不在包内。

## 跑一个场景

准备完整的本地 [`google/diffusiongemma-26B-A4B-it` Hugging Face 快照](https://huggingface.co/google/diffusiongemma-26B-A4B-it)及分词器。读取的是 Transformers 格式，不是 GGUF。已对接的上游版本为 `cd40195554d3cfcb56f34b9adfb66efc790ed5b6`。先在自己的 Python 环境安装与硬件匹配的 PyTorch（26B 使用支持 BF16 且显存足够的 GPU），再在**本 README 所在目录**执行：

```text
python -m pip install -r requirements.txt
python -m model.plan_decode --model-dir "/path/to/local/model" --scene scene.json --device cuda:0
```

把路径换成自己的本地目录。命令向标准输出写 JSON：`public_tape` 是外部公告与实际发表的共同记录，`generated_increments` 只列模型发表的增量，`decisions` 说明各帧是否提交或没有提交。这些是运行结果，没有预设正确台词。

不传 `--adapter` 时，基座冻结，新增参数按固定种子初始化。已有本方案的兼容适配器可加 `--adapter "/path/to/adapter.safetensors"`；读取时会核对基座修订、时钟和适配器格式。建议保留 Hugging Face 的 `models--.../snapshots/<revision>` 目录结构。两方案的适配器不可互换。包内没有基座权重或已训练的适配器。

## 怎样给输入

[scene.json](scene.json) 是两名工作人员的自由运行输入。角色和任务由 `channels` 声明，不从对话推断人数。场外事件写在对应帧的 `external`；它们在帧尾公开，所有人从下一帧起才能使用。每帧 250 ms，每人可向前看 8 帧，每帧最多 32 个正文词元。帧是场景时间单位，不要求设备在 250 ms 内算完一帧。

- `work` 给定每个角色在本帧可以做几次广播去噪；`thought_work` 给定私步次数。算了一步不等于公开一句话。两张表可分开安排。
- 角色私有初始条件可写在 `channels[].role_text`；已有起始准备也可用顶层 `private_seed_text`，为每个角色显式给出一段文字（没有则用空字符串）。方案1不接收方案3的逐帧私有文本输入 `private_inputs`。
- 修改 [scene.json](scene.json) 就能换人、换任务或换公告；不要把期望模型输出的台词放入公告。

## 实验对照改变什么，保留什么

1. **改变私域表示。** [`PatchDecoder`](model/patch_model.py) 除了连续状态，还有带词位的思考稿。一次私步产生私有词分布并更新连续状态，[`PatchWorld._thought_write`](model/patch_world.py) 更新本人思考稿。想出的候选词不会作为本人台词直接公开。
2. **保留读取方向。** [`joint_hidden`](model/shared_attention.py) 复用原生 QKV；广播能逐层读本人思考稿的表示，思考稿不反读未发广播稿。只读广播时，思考域作为只读来源。其他人没有直接读取该角色两份私稿的注意力边。
3. **保留相同的输出合同。** 主体仍在有世界帧地址的广播稿上做去噪，每帧预测文字和公开量；[`PatchWorld._settle`](model/patch_world.py) 只在帧尾结算当期有效提案，下一帧才进入各人的可见历史。对照的是私域表示，不是另一套发言规则。

采样器参考 [llama.cpp 的对应提交](https://github.com/danielhanchen/llama.cpp/tree/604a809e1794852d801d2fab2ef0f1fc937c21a0)，其原始许可见 [NOTICES](NOTICES/llama.cpp-LICENSE.txt)。
