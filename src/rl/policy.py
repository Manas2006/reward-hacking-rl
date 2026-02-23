"""Policy: load code LM and generate completions."""
from __future__ import annotations

from typing import Any

import torch


def load_model_and_tokenizer(
    model_name: str,
    device: str | None = None,
    use_peft: bool = False,
) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if device is None else None,
    )
    if device and "cuda" in device:
        model = model.to(device)
    if use_peft:
        from peft import get_peft_model, LoraConfig
        peft_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, task_type="CAUSAL_LM")
        model = get_peft_model(model, peft_config)
    model.eval()
    return model, tokenizer


def generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 1.0,
    do_sample: bool = True,
    pad_token_id: int | None = None,
) -> tuple[list[str], list[list[int]]]:
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=pad_token_id,
        )
    completions = []
    response_ids_list = []
    for i, (input_ids, output_ids) in enumerate(zip(inputs["input_ids"], out)):
        input_len = input_ids.shape[0]
        response_ids = output_ids[input_len:].tolist()
        response_ids_list.append(response_ids)
        text = tokenizer.decode(response_ids, skip_special_tokens=True)
        completions.append(text)
    return completions, response_ids_list
