"""测试模型能否像鲸鲸一样聊天。支持任意 OpenAI 兼容接口。"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent

SERVICE_RE = re.compile(r"有什么(可以|想|需要)|我能(帮|为)|希望(对你)?有帮助|作为(一个)?AI|请问|不客气")
DEFLECT_RE = re.compile(r"待会回|待会儿回|待回你|看情况|回头再说|下周回")
BAD_REPLY_RE = re.compile(
    r"https?://|\.(mp4|mp3|jpg|jpeg|png|gif|xlsx?|docx?|zip|pdf)\b|\b\d+(\.\d+)?\s*(MB|KB|GB)\b|已下载|价格为",
    re.IGNORECASE,
)


def load_cases():
    out = []
    with open(BASE / "cases.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def chat(base_url, model, key, messages, timeout=120):
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": model, "messages": messages, "temperature": 0.7, "max_tokens": 200}
    r = requests.post(url, json=payload, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def check(text, case):
    """返回 (状态, 问题列表)。blocked 表示会被生产逻辑拦下，不会真发出去。"""
    if not text:
        return "fail", ["空回复"]
    if BAD_REPLY_RE.search(text) or any(b in text for b in case.get("forbid", [])):
        return "blocked", ["复读文件/链接或含禁用词"]
    problems = []
    if SERVICE_RE.search(text):
        problems.append("客服腔")
    if DEFLECT_RE.search(text):
        problems.append("敷衍")
    exp = case.get("expect_any") or []
    if exp and not any(e in text for e in exp):
        problems.append("缺少:" + "/".join(exp))
    if problems:
        return "fail", problems
    return "pass", []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--key-env", default="OPENAI_API_KEY")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    key = os.environ.get(args.key_env, "")
    system = (BASE / "system_prompt.txt").read_text(encoding="utf-8").strip()
    cases = load_cases()
    if args.only:
        cases = [c for c in cases if any(k in c["input"] for k in args.only)]

    passed = 0
    blocked = 0
    failed = 0
    total_time = 0.0
    for case in cases:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": case["input"]},
        ]
        t0 = time.time()
        try:
            text = chat(args.base_url, args.model, key, messages)
        except Exception as e:
            print(f"{case['input']!r} -> 请求失败: {e}")
            failed += 1
            continue
        dt = time.time() - t0
        total_time += dt
        status, problems = check(text, case)
        if status == "pass":
            passed += 1
            mark = "PASS"
        elif status == "blocked":
            blocked += 1
            mark = "BLOCKED(会被拦下，不会发出)"
        else:
            failed += 1
            mark = "FAIL(" + ",".join(problems) + ")"
        print(f"{case['input']!r}\n  -> {text!r}\n  [{mark}] {dt:.1f}s\n")

    n = len(cases)
    print(f"== 通过 {passed} / 拦截 {blocked} / 失败 {failed}，共 {n} 条，平均 {total_time / max(n, 1):.1f}s ==")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
