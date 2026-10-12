"""Smoke test for a MiniCPM-V 4.7 lane: thinking on/off, a tool call, Apex code, an image."""

import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "minicpm-v-4.7"
OFF = {"enable_thinking": False}


def call(label, body):
    body = {"model": MODEL, "temperature": 0, **body}
    req = urllib.request.Request(
        f"{BASE}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=900))
    choice = r["choices"][0]
    m, u = choice["message"], r["usage"]
    rc = m.get("reasoning") or m.get("reasoning_content") or ""
    print(
        f"{label}: {time.time() - t:5.1f}s finish={choice['finish_reason']} prompt={u['prompt_tokens']}"
        f" completion={u['completion_tokens']} reasoning_chars={len(rc)}"
    )
    print("   content:", (m.get("content") or "")[:200].replace("\n", " "))
    for c in m.get("tool_calls") or []:
        print("   tool:", c["function"]["name"], c["function"]["arguments"])


marbles = [
    {
        "role": "user",
        "content": "A bag has 3 red and 5 blue marbles. Two are drawn without replacement. "
        "What is the probability both are red? Answer as a fraction.",
    }
]
call("thinking on (default)", {"messages": marbles, "max_tokens": 8000})
call("thinking off", {"messages": marbles, "max_tokens": 800, "chat_template_kwargs": OFF})

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather forecast",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["city", "days"],
            },
        },
    }
]
call(
    "tool call",
    {
        "messages": [{"role": "user", "content": "Weather in Brisbane today and tomorrow? Use the tool."}],
        "tools": tools,
        "max_tokens": 400,
        "chat_template_kwargs": OFF,
    },
)
call(
    "apex",
    {
        "messages": [
            {
                "role": "user",
                "content": "Write a bulkified Apex trigger on Opportunity that sets Account.Last_Won_Date__c "
                "when an opportunity becomes Closed Won. Code only.",
            }
        ],
        "max_tokens": 1500,
        "chat_template_kwargs": OFF,
    },
)
call(
    "vision",
    {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://huggingface.co/datasets/openbmb/DemoCase/resolve/main/refract.png"},
                    },
                    {"type": "text", "text": "Describe this image in one sentence."},
                ],
            }
        ],
        "max_tokens": 200,
        "chat_template_kwargs": OFF,
    },
)
