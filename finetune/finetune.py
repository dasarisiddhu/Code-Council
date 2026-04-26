"""
finetune.py  —  Fine-tune any of the three council models with QLoRA
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Uses Unsloth for 2x faster training + 60% less VRAM than plain PEFT.

Usage:
  # Fine-tune DeepSeek on your code data
  python finetune/finetune.py --model deepseek --data_dir ../data

  # Fine-tune Qwen
  python finetune/finetune.py --model qwen --data_dir ../data

  # Fine-tune CodeLlama
  python finetune/finetune.py --model codellama --data_dir ../data

  # After fine-tuning, push to Ollama (see bottom of this file)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
import os
import sys
import argparse
from pathlib import Path
from typing import Optional

# ── Model registry ────────────────────────────────────────────────────────────
# Map short names → HuggingFace model IDs
MODEL_REGISTRY = {
    "deepseek": "deepseek-ai/deepseek-coder-1.3b-instruct",
    "qwen":     "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "codellama":"codellama/CodeLlama-7b-hf",
}

# ── Chat templates ─────────────────────────────────────────────────────────────
CHAT_TEMPLATES = {
    "deepseek": (
        "### Instruction:\n{instruction}\n\n"
        "### Response:\n{response}\n<|EOT|>"
    ),
    "qwen": (
        "<|im_start|>system\nYou are a coding assistant.<|im_end|>\n"
        "<|im_start|>user\n{instruction}<|im_end|>\n"
        "<|im_start|>assistant\n{response}<|im_end|>"
    ),
    "codellama": (
        "[INST] {instruction} [/INST] {response} </s>"
    ),
}


# ── Data loading ──────────────────────────────────────────────────────────────

CODE_EXTENSIONS = {
    ".py",".js",".ts",".cpp",".c",".h",".java",
    ".go",".rs",".rb",".php",".cs",".swift",".kt",
    ".sh",".sql",".r",".scala",".lua",
}

def load_code_files(data_dir: str, max_files: int = 50_000):
    """Load code files as instruction/response pairs."""
    from datasets import Dataset

    files = []
    for ext in CODE_EXTENSIONS:
        files.extend(Path(data_dir).rglob(f"*{ext}"))
    files = files[:max_files]

    print(f"Loading {len(files):,} code files from '{data_dir}'...")

    pairs = []
    for fp in files:
        try:
            code = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if len(code) < 50 or len(code) > 8000:
                continue
            # Create instruction/response pairs
            # For code files: instruction = "Complete/write this code", response = code
            pairs.append({
                "instruction": f"Write a {fp.suffix[1:]} program that implements the following:\n{fp.stem.replace('_',' ')}",
                "response":    code,
                "file":        str(fp.name),
            })
        except Exception:
            continue

    print(f"Created {len(pairs):,} training pairs")
    return Dataset.from_list(pairs)


# ── Fine-tuning ───────────────────────────────────────────────────────────────

def finetune(
    model_key:  str,
    data_dir:   str,
    output_dir: str    = "finetuned",
    max_steps:  int    = 1000,
    batch_size: int    = 2,
    lr:         float  = 2e-4,
    seq_len:    int    = 1024,
    max_files:  int    = 50_000,
    lora_rank:  int    = 16,
):
    print(f"\nFine-tuning: {model_key} ({MODEL_REGISTRY[model_key]})")
    print(f"Data: {data_dir}  |  Steps: {max_steps}  |  LoRA rank: {lora_rank}\n")

    # ── Try Unsloth first (fastest) ───────────────────────────────────────────
    use_unsloth = False
    try:
        from unsloth import FastLanguageModel
        use_unsloth = True
        print("Using Unsloth (fast mode) ✓")
    except ImportError:
        print("Unsloth not installed — falling back to plain PEFT + BitsAndBytes")
        print("For 2x speed: pip install unsloth\n")

    model_id = MODEL_REGISTRY[model_key]

    if use_unsloth:
        _finetune_unsloth(model_id, model_key, data_dir, output_dir,
                          max_steps, batch_size, lr, seq_len, max_files, lora_rank)
    else:
        _finetune_peft(model_id, model_key, data_dir, output_dir,
                       max_steps, batch_size, lr, seq_len, max_files, lora_rank)


def _finetune_unsloth(model_id, model_key, data_dir, output_dir,
                      max_steps, batch_size, lr, seq_len, max_files, lora_rank):
    from unsloth import FastLanguageModel
    import torch
    from trl import SFTTrainer
    from transformers import TrainingArguments

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name       = model_id,
        max_seq_length   = seq_len,
        dtype            = None,     # auto-detect
        load_in_4bit     = True,     # 4-bit quantisation
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r                  = lora_rank,
        target_modules     = ["q_proj","k_proj","v_proj","o_proj",
                               "gate_proj","up_proj","down_proj"],
        lora_alpha         = lora_rank * 2,
        lora_dropout       = 0.05,
        bias               = "none",
        use_gradient_checkpointing = "unsloth",
        random_state       = 42,
    )

    dataset = load_code_files(data_dir, max_files)
    template = CHAT_TEMPLATES[model_key]

    def format_sample(sample):
        return {"text": template.format(
            instruction=sample["instruction"],
            response=sample["response"]
        )}

    dataset = dataset.map(format_sample)

    trainer = SFTTrainer(
        model          = model,
        tokenizer      = tokenizer,
        train_dataset  = dataset,
        dataset_text_field = "text",
        max_seq_length = seq_len,
        args = TrainingArguments(
            per_device_train_batch_size    = batch_size,
            gradient_accumulation_steps    = 4,
            warmup_steps                   = 100,
            max_steps                      = max_steps,
            learning_rate                  = lr,
            fp16                           = not torch.cuda.is_bf16_supported(),
            bf16                           = torch.cuda.is_bf16_supported(),
            logging_steps                  = 10,
            optim                          = "adamw_8bit",
            weight_decay                   = 0.01,
            lr_scheduler_type              = "cosine",
            output_dir                     = output_dir,
            save_steps                     = 200,
            save_total_limit               = 2,
        ),
    )

    print("Starting fine-tuning...")
    trainer.train()

    # Save merged model (LoRA merged into base)
    merged_path = os.path.join(output_dir, f"{model_key}_merged")
    model.save_pretrained_merged(merged_path, tokenizer,
                                  save_method="merged_16bit")
    print(f"\n✓ Saved merged model → {merged_path}")
    _print_ollama_import_instructions(model_key, merged_path)


def _finetune_peft(model_id, model_key, data_dir, output_dir,
                   max_steps, batch_size, lr, seq_len, max_files, lora_rank):
    """Fallback: plain HF PEFT + BitsAndBytes."""
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                               TrainingArguments, BitsAndBytesConfig)
    from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
    from trl import SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit              = True,
        bnb_4bit_quant_type       = "nf4",
        bnb_4bit_compute_dtype    = torch.float16,
        bnb_4bit_use_double_quant = True,
    )

    print(f"Loading {model_id} in 4-bit...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model     = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config = bnb_config,
        device_map          = "auto",
        trust_remote_code   = True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r              = lora_rank,
        lora_alpha     = lora_rank * 2,
        target_modules = ["q_proj","k_proj","v_proj","o_proj",
                          "gate_proj","up_proj","down_proj"],
        lora_dropout   = 0.05,
        bias           = "none",
        task_type      = TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset  = load_code_files(data_dir, max_files)
    template = CHAT_TEMPLATES[model_key]

    def format_sample(s):
        return {"text": template.format(
            instruction=s["instruction"], response=s["response"]
        )}
    dataset = dataset.map(format_sample)

    trainer = SFTTrainer(
        model              = model,
        tokenizer          = tokenizer,
        train_dataset      = dataset,
        dataset_text_field = "text",
        max_seq_length     = seq_len,
        args = TrainingArguments(
            per_device_train_batch_size = batch_size,
            gradient_accumulation_steps = 4,
            warmup_steps                = 100,
            max_steps                   = max_steps,
            learning_rate               = lr,
            fp16                        = True,
            logging_steps               = 10,
            output_dir                  = output_dir,
            save_steps                  = 200,
            save_total_limit            = 2,
            optim                       = "paged_adamw_8bit",
        ),
    )

    print("Starting fine-tuning...")
    trainer.train()

    adapter_path = os.path.join(output_dir, f"{model_key}_lora")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"\n✓ Saved LoRA adapters → {adapter_path}")
    print("Note: use PEFT to merge adapters before Ollama import.")
    _print_ollama_import_instructions(model_key, adapter_path)


def _print_ollama_import_instructions(model_key: str, model_path: str):
    print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Next: Import fine-tuned model into Ollama
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Convert to GGUF:
   pip install llama-cpp-python
   python -c "
   from llama_cpp import llama_model_quantize
   # Or use llama.cpp convert script:
   # python convert.py {model_path} --outtype f16
   "

2. Create Modelfile:
   echo 'FROM {model_path}/model.gguf' > Modelfile_{model_key}

3. Import to Ollama:
   ollama create {model_key}-finetuned -f Modelfile_{model_key}

4. Update council/core/config.py:
   model = "{model_key}-finetuned"  # in the AGENTS list

5. Run the council:
   python council.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tune council models with QLoRA")
    p.add_argument("--model",      choices=list(MODEL_REGISTRY.keys()),
                   required=True,  help="Which model to fine-tune")
    p.add_argument("--data_dir",   default="../data",
                   help="Directory with code files")
    p.add_argument("--output_dir", default="finetuned",
                   help="Output directory for checkpoints")
    p.add_argument("--max_steps",  type=int, default=1000,
                   help="Training steps (1000 ≈ 2-3 hrs on RTX 3050)")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr",         type=float, default=2e-4)
    p.add_argument("--seq_len",    type=int, default=1024)
    p.add_argument("--max_files",  type=int, default=50_000)
    p.add_argument("--lora_rank",  type=int, default=16,
                   help="LoRA rank (higher = more params trained, more VRAM)")
    args = p.parse_args()

    finetune(
        model_key  = args.model,
        data_dir   = args.data_dir,
        output_dir = args.output_dir,
        max_steps  = args.max_steps,
        batch_size = args.batch_size,
        lr         = args.lr,
        seq_len    = args.seq_len,
        max_files  = args.max_files,
        lora_rank  = args.lora_rank,
    )
