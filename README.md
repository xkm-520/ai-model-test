# ai-model-test

测试模型「能不能像鲸鲸那样聊天」的小工具。纯文本，不依赖 QQ。

## 用法

```bash
pip install requests

# 本地 LM Studio（默认）
python test_chat.py

# 任意 OpenAI 兼容接口
python test_chat.py --base-url https://api.deepseek.com/v1 --model deepseek-chat --key-env OPENAI_API_KEY

# 只跑某几条
python test_chat.py --only 面试 鲸鲸
```

key 只从环境变量读，不进仓库、不进日志。

## 输出什么

每条用例打印：回复内容、耗时、是否命中「客服腔 / 敷衍 / 复读文件名」检查。

最后给出汇总：通过条数、平均耗时。

## 文件

- `system_prompt.txt`：鲸鲸人设
- `cases.jsonl`：测试用例（输入 + 期望特征）
- `test_chat.py`：测试脚本
- `.github/workflows/test.yml`：手动触发的工作流（需要自己配 Secret，默认不跑）
