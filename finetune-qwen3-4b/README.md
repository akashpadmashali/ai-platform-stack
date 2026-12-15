# Qwen3-4B QLoRA Fine-Tuning (`Qwen3-4B-Tools-LoRA`)

Fine-tunes `Qwen/Qwen3-4B` on an NVIDIA Quadro RTX 5000 (`16 GB`) for zero-shot Excalidraw MCP `create_view` diagram generation, Stirling PDF tool calls, and general function calling / instruction following, then converts the adapter to GGUF for dynamic LoRA serving in `llama.cpp`.

## Dataset (`build_dataset.py`)

Combined non-gated dataset rendered with `Qwen/Qwen3-4B` native chat + tool templates (`432` train / `36` eval):
- **Excalidraw MCP (`128`):** Schema-validated pipeline & hub architecture diagrams targeting `create_view`
- **Stirling PDF (`40`):** Tool calls covering `extract_pdf_text`, `html_to_pdf`, `add_pdf_watermark`, `redact_pdf_text`, `compress_pdf`, `merge_attached_pdfs`, and `add_pdf_password`
- **`NousResearch/hermes-function-calling-v1` (`180`):** Single-turn tool calling (`func_calling_singleturn`)
- **`HuggingFaceH4/no_robots` (`120`):** Instruction-following examples to retain general chat capability

## QLoRA Configuration (`train_qlora.py`)

- **Quantization:** 4-bit NF4 (`bnb_4bit_compute_dtype=torch.float16`, double quant)
- **LoRA:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']`
- **Schedule:** `max_length=1536`, `2` epochs (`216` steps, `1218.39s`)

## Observed Training & Eval Metrics

- **Baseline Eval:** `eval_loss = 2.5089`, `eval_mean_token_accuracy = 0.6533`
- **Final Train:** `train_loss = 0.5678`, `mean_token_accuracy = 0.8031` (`step 210: loss = 0.3442, acc = 0.8727`)
- **Final Eval:** `eval_loss = 0.9526` (`step 200 eval_mean_token_accuracy = 0.7818`)

## Usage & GGUF Conversion

```bash
export HF_TOKEN=hf_your_token_here
pip install -r requirements.txt
python3 build_dataset.py
python3 train_qlora.py
python3 /path/to/llama.cpp/convert_lora_to_gguf.py \
  --base Qwen/Qwen3-4B \
  --outfile qwen3-4b-tools-lora.gguf \
  --outtype f16 \
  adapter_out/
```

Stage `qwen3-4b-tools-lora.gguf` (`64 MB`, `504` tensors) on the NAS (`/mnt/nas-models/k40c/`) and reference it via `lora = /models/k40c/qwen3-4b-tools-lora.gguf` in `qwen4b.ini`.

