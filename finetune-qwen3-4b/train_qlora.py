import os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

HF_TOKEN = os.environ.get('HF_TOKEN')
MODEL_ID = 'Qwen/Qwen3-4B'
OUT_DIR = '/home/ccbd/finetune_qwen3_4b/adapter_out'

print('Loading tokenizer & datasets...', flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

train_ds = load_dataset('json', data_files='/home/ccbd/finetune_qwen3_4b/train.jsonl', split='train')
eval_ds = load_dataset('json', data_files='/home/ccbd/finetune_qwen3_4b/eval.jsonl', split='train')

print('Loading Qwen/Qwen3-4B in 4-bit NF4...', flush=True)
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    token=HF_TOKEN,
    quantization_config=bnb_cfg,
    device_map={'': 0},
    torch_dtype=torch.float16,
)
model.config.use_cache = False

lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias='none',
    task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
)

args = SFTConfig(
    output_dir=OUT_DIR,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=1.5e-4,
    num_train_epochs=2,
    lr_scheduler_type='cosine',
    warmup_ratio=0.05,
    optim='paged_adamw_8bit',
    fp16=True,
    fp16_full_eval=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False},
    max_length=1536,
    dataset_text_field='text',
    eval_strategy='steps',
    eval_steps=50,
    eval_on_start=True,
    logging_steps=10,
    save_strategy='no',
    report_to='none',
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    processing_class=tok,
    peft_config=lora_cfg,
)

print('Starting QLoRA training...', flush=True)
res = trainer.train()
final_eval = trainer.evaluate()
print('TRAIN_METRICS:', res.metrics, flush=True)
print('FINAL_EVAL:', final_eval, flush=True)
trainer.save_model(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print('SAVED_ADAPTER_TO:', OUT_DIR, flush=True)
