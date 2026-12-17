"""
Shared model I/O for Part B scripts that may run either Qwen3-32B or gpt-oss-120b.

- Qwen: JSON is enforced by guided decoding (structured outputs), thinking off.
- gpt-oss: guided decoding would constrain its reasoning channel too, so it reasons freely (effort set in the system
  prompt) and the JSON object is parsed from its final answer.
"""
import json

DEFAULTS = {"qwen": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
            "gptoss": ("openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a")}


def is_gptoss(model):
    return "gpt-oss" in model


def extract_json(raw, required=None):
    """First JSON object in gpt-oss's final answer (text after the last 'assistantfinal' marker if present),
    parsed with raw_decode so braces inside strings (code, prose) do not confuse it."""
    if raw is None:
        return None
    parts = [raw.rsplit("assistantfinal", 1)[-1], raw] if "assistantfinal" in raw else [raw]
    dec = json.JSONDecoder()
    for text in parts:
        i = text.find("{")
        while i != -1:
            try:
                obj, _ = dec.raw_decode(text[i:])
                if isinstance(obj, dict) and (required is None or required in obj):
                    return obj
            except json.JSONDecodeError:
                pass
            i = text.find("{", i + 1)
    return None


class Model:
    def __init__(self, model, revision, max_model_len=16384):
        from vllm import LLM
        self.name = model
        self.gptoss = is_gptoss(model)
        self.llm = LLM(model=model, revision=revision, max_model_len=max_model_len, gpu_memory_utilization=0.92,
                       seed=0, enable_prefix_caching=True)
        self.tok = self.llm.get_tokenizer()

    def ntok(self, text):
        return len(self.tok.encode(text))

    def ask_json(self, system, users, schema, max_tokens, required, effort="low", temperature=0.0):
        """One JSON object per user prompt (None when it cannot be parsed). max_tokens: int or list."""
        from vllm import SamplingParams
        caps = max_tokens if isinstance(max_tokens, list) else [max_tokens] * len(users)
        if self.gptoss:
            sys_msg = (f"{system}\nReasoning: {effort}\nReply with only a JSON object matching this schema: "
                       f"{json.dumps(schema)}")
            params = [SamplingParams(temperature=temperature, max_tokens=c + 2500) for c in caps]
            msgs = [[{"role": "system", "content": sys_msg}, {"role": "user", "content": u}] for u in users]
            outs = self.llm.chat(msgs, params, use_tqdm=True)
            return [extract_json(o.outputs[0].text, required) for o in outs]
        try:
            from vllm.sampling_params import StructuredOutputsParams
            mk = lambda c: SamplingParams(temperature=temperature, max_tokens=c,
                                          structured_outputs=StructuredOutputsParams(json=schema))
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            mk = lambda c: SamplingParams(temperature=temperature, max_tokens=c,
                                          guided_decoding=GuidedDecodingParams(json=schema))
        msgs = [[{"role": "system", "content": system}, {"role": "user", "content": u}] for u in users]
        outs = self.llm.chat(msgs, [mk(c) for c in caps], use_tqdm=True,
                             chat_template_kwargs={"enable_thinking": False})
        res = []
        for o in outs:
            try:
                obj = json.loads(o.outputs[0].text)
                res.append(obj if required is None or required in obj else None)
            except Exception:  # noqa: BLE001
                res.append(None)
        return res

    def chat_text(self, system, users, max_tokens, effort="low"):
        """Plain-text replies (the final answer only, for gpt-oss)."""
        from vllm import SamplingParams
        sys_msg = f"{system}\nReasoning: {effort}" if self.gptoss else system
        msgs = [[{"role": "system", "content": sys_msg}, {"role": "user", "content": u}] for u in users]
        params = SamplingParams(temperature=0.0, max_tokens=max_tokens + (2000 if self.gptoss else 0))
        kw = {} if self.gptoss else {"chat_template_kwargs": {"enable_thinking": False}}
        outs = self.llm.chat(msgs, params, use_tqdm=True, **kw)
        return [o.outputs[0].text.rsplit("assistantfinal", 1)[-1].strip() for o in outs]
