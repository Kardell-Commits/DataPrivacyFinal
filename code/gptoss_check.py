"""2-minute check that gpt-oss-120b loads in this vLLM on one A100 80GB and returns parseable JSON."""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ATTACKER", "gptoss")
import attacker  # noqa: E402

b = attacker.Backend()
r = b.ask("You are a helpful assistant.", ["Return a JSON object with keys city and state for the capital of Texas."],
          {"type": "object", "properties": {"city": {"type": "string"}, "state": {"type": "string"}}}, 200)
print("PARSED:", json.dumps(r))
raw = b.llm.chat([[{"role": "user", "content": "Say hi in JSON {\"msg\": ...}"}]],
                 __import__("vllm").SamplingParams(temperature=0, max_tokens=400))[0].outputs[0].text
print("RAW TAIL:", raw[-300:])
