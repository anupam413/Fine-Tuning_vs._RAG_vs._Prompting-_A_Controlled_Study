"""Hugging Face transformers generator (pip install -e ".[train]"): chat template, left-padded batches,
greedy decoding, optional LoRA adapter loaded with peft. Runs on CPU with a 0.5B model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ftstudy.config import ModelConfig

SIMPLE_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}\n{% endfor %}"
                   "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")


def ensure_chat_template(tok: Any) -> Any:
    """Instruct models ship a chat template; tiny test models may not, so give them a plain one."""
    if not getattr(tok, "chat_template", None):
        tok.chat_template = SIMPLE_TEMPLATE
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def count_prompt_tokens(tok: Any, messages: list[dict[str, str]]) -> int:
    """Tokens in the prompt exactly as generate() sends it: the chat template rendered to text, then tokenized.
    Not len(apply_chat_template(..., tokenize=True)): transformers 5 returns a dict there (input_ids and
    attention_mask), so that counted 2 for every prompt in the first Nautilus study (2026-12-22)."""
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def _dtype(name: str) -> Any:
    import torch

    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


class HFGenerator:
    def __init__(self, cfg: ModelConfig, adapter_dir: Path | None = None, model: Any = None, tokenizer: Any = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.name = cfg.name + (f"+lora({Path(adapter_dir).name})" if adapter_dir else "")
        self.tok = tokenizer or AutoTokenizer.from_pretrained(str(adapter_dir) if adapter_dir else cfg.name)
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(cfg.name, dtype=_dtype(cfg.dtype))
            if adapter_dir:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(adapter_dir))
            model.to(cfg.device)
        self.model = model
        ensure_chat_template(self.tok)

    @classmethod
    def from_model(cls, cfg: ModelConfig, model: Any, tokenizer: Any) -> HFGenerator:
        """Wrap a model that is being trained (validation during fine-tuning)."""
        return cls(cfg, None, model=model, tokenizer=tokenizer)

    def count_tokens(self, messages: list[dict[str, str]]) -> int:
        return count_prompt_tokens(self.tok, messages)

    def generate(self, batch: list[list[dict[str, str]]]) -> list[str]:
        import torch

        prompts = [self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in batch]
        self.tok.padding_side = "left"
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.cfg.device)
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.cfg.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        if was_training:
            self.model.train()
        new = out[:, enc["input_ids"].shape[1]:]
        return [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]
