# V3.1 · 连续私态与广播文字画布

**主线推理架构。** 每个角色维护一份连续私态和一份未发表的广播文字稿。私下处理新信息不必生成一串“内心台词”；轮到广播计算时，角色可以在自己的在途稿上继续去噪。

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
- 若某件事只让 A 知道，给该帧加入例如 `"private_inputs": {"A": "节目单已放在入口桌上。"}`，并给 A 至少一次私步。这条输入只投递给 A 的首个私步，不写入公共历史。
- 修改 [scene.json](scene.json) 就能换人、换任务或换公告；不要把期望模型输出的台词放入公告。

## 从一次私有经历追到一次公开发表

1. **只让当事人知道。** [`private_tokens`](model/plan_io.py) 按角色投递本帧的私人文本；[`ContinuousPatchDecoder`](model/continuous_model.py) 依词序将观察合入旧态，用一行非词表查询做私步并写回。只做私步时，广播硬稿不变。
2. **在原稿上改念。** [`read_patches`](model/patch_model.py) 定义思考行与广播行的读取方向，[`joint_hidden`](model/shared_attention.py) 在原生层上执行。本人的广播可以参考私态，也可以直接读已公开的消息；其他人没有直接读这份私稿的边。该掩码不是信息安全保证：冻结 26B 的既有运行中，他人发表前的读出曾出现非零数值差异。
3. **到点才成为事实。** 候选帧号由时钟给定，每帧写什么、写几个词元由前向预测。[`PatchWorld`](model/patch_world.py) 保留重叠帧的在途硬稿；帧尾只提交当前仍有效的增量，别人从下一帧才看得到。[`decode_scene`](model/patch_decode.py) 把公共记录和实际发言交给调用方。

采样器参考 [llama.cpp 的对应提交](https://github.com/danielhanchen/llama.cpp/tree/604a809e1794852d801d2fab2ef0f1fc937c21a0)，其原始许可见 [NOTICES](NOTICES/llama.cpp-LICENSE.txt)。
