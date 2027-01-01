#!/usr/bin/env python3
"""The exact prompts behind SUMMARY.md: python3 prompts.py > prompts.json

prefill: five prompts of about 8,000 tokens, each sent once per start, max_tokens 60. Two starts make the ten values.
decode:  two warm-up prompts that are not counted, then four tasks of 600 tokens.
Every request: temperature 0, stream true, "chat_template_kwargs": {"enable_thinking": false}.
Before the first one, a short "Say hello in one short sentence." with max_tokens 16.
Prefill speed is the engine's own value. Decode speed is tokens divided by the time from the first to the last word, as the client sees it.
"""
import json
import random

TOWNS = "Alton Brisk Corby Denham Elmswell Farrow Gosford Harwick Ilford Jarrow Kelso Ludlow".split()
GOODS = "lamps ropes valves lenses bolts maps clocks filters".split()


def prefill_prompts():
    out = []
    for seed in range(500, 505):
        r = random.Random(seed)
        recs = [(1000 + i, r.choice(TOWNS), r.randint(100, 999), r.choice(GOODS), r.randint(1, 28)) for i in range(307)]
        r.shuffle(recs)
        asked = [recs[20], recs[150], recs[280]]
        text = "\n".join(f"Record {n}: the {t} depot holds {c} {g}, checked on day {d}." for n, t, c, g, d in recs)
        text += "\n\nHow many items are in records " + ", ".join(str(x[0]) for x in asked)
        text += "? Answer with the three numbers in that order, separated by commas."
        out.append({"prompt": text, "answer": [str(x[2]) for x in asked], "max_tokens": 60})
    return out


DECODE = {
    "code": "Write a complete Python module for an LRU cache with TTL expiry, thread safety, statistics and unit tests. Code only.",
    "prose": "Write a long, detailed essay about how lighthouses changed coastal trade in the nineteenth century.",
    "json": "Generate a JSON array of 40 fictional employees with id, name, email, department, salary, start_date and skills. JSON only.",
    "html": "Write a single-file HTML page with an animated SVG of a pelican riding a bicycle, with comments explaining each part.",
}
WARM_UP = [
    {"prompt": DECODE["code"] + " Keep it simple.", "max_tokens": 600},
    {"prompt": DECODE["html"] + " Keep it simple.", "max_tokens": 300},
]

if __name__ == "__main__":
    print(json.dumps({"prefill": prefill_prompts(), "warm_up": WARM_UP,
                      "decode": [{"task": k, "prompt": v, "max_tokens": 600} for k, v in DECODE.items()]}, indent=1))
