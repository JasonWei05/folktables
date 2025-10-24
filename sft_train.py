#!/usr/bin/env python3
import os
import json
import argparse
import csv
from typing import List, Dict, Any, Optional

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, TrainerCallback
from trl import SFTTrainer
import torch
import os
from dataclasses import dataclass

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use 0 since GPU 4 becomes device 0


def load_jsonl(path: str) -> List[Dict]:
    data: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def main(depth):
    parser = argparse.ArgumentParser()
    # parser.add_argument("--depth", type=int, default=depth)
    # args = parser.parse_args()
    # depth = args.depth
    
    parser.add_argument("--data_path", type=str, default=os.path.join(os.path.dirname(__file__), f"/home/ubuntu/jason/folktables/train_sft_data_depth_{depth}.jsonl"))
    parser.add_argument("--output_dir", type=str, default=os.path.join(os.path.dirname(__file__), f"outputs_sft_{depth}"))
    parser.add_argument("--model_name", type=str, default="/home/ubuntu/jason/folktables/Qwen2.5-3B-Instruct")
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=32)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    args = parser.parse_args()

# python sft_train.py --depth 2
# python sft_train.py --depth 3
# python sft_train.py --depth 4
# python sft_train.py --depth 5




    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True, padding_side="left")
    if tokenizer.chat_template is None:
        tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'user' %}{{ '<|im_start|>user\n' + message['content'] + '<|im_end|>\n' }}{% elif message['role'] == 'assistant' %}{{ '<|im_start|>assistant\n' + message['content'] + '<|im_end|>\n' }}{% endif %}{% endfor %}"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        trust_remote_code=True,
        device_map="auto",  # Let transformers handle device mapping automatically
    )

    print(f"Loading SFT data: {args.data_path}")
    raw = load_jsonl(args.data_path)[:25600]
    print("len(raw):", len(raw))
    ds = Dataset.from_list(raw)
    ds = ds.shuffle(seed=42)


    def to_features(example: Dict[str, Any]) -> Dict[str, Any]:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        enc = tokenizer(
            text,
            truncation=True,
            max_length=args.max_seq_length,
        )
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    ds = ds.map(to_features, remove_columns=ds.column_names)

    # Use the messages format directly - SFTTrainer can handle this automatically
    # and will properly mask system/user tokens when using messages format
    print(f"Dataset size: {len(raw)}")
    print("Sample messages:")
    print(raw[0]["messages"])
    print()

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        warmup_ratio=0.0,
        weight_decay=0.01,
        logging_steps=1,
        save_steps=500,
        save_total_limit=0,
        bf16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        max_grad_norm=1.0,
        report_to=[],
        # evaluation_strategy="steps",
        # eval_steps=args.eval_steps,
        # per_device_eval_batch_size=args.per_device_eval_batch_size,
    )

    @dataclass
    class LastAfterTemplateCollator:
        tokenizer: AutoTokenizer
        template: str

        def __post_init__(self) -> None:
            self.template_ids = self.tokenizer.encode(self.template, add_special_tokens=False)
            self.found_count = 0
            self.not_found_count = 0
            print(f"Template: '{self.template}'")
            print(f"Template token IDs: {self.template_ids}")

        def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
            batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
            input_ids: torch.Tensor = batch["input_ids"]
            labels: torch.Tensor = input_ids.clone()

            for i in range(input_ids.size(0)):
                ids_list = input_ids[i].tolist()
                start_idx = self._rfind_subsequence(ids_list, self.template_ids)
                if start_idx is None:
                    labels[i].fill_(-100)
                    self.not_found_count += 1
                    if self.not_found_count <= 3:  # Print first few for debugging
                        decoded = self.tokenizer.decode(input_ids[i], skip_special_tokens=False)
                        print(f"\n=== Template NOT found in sequence {self.not_found_count} ===")
                        print(f"Last 200 chars: {decoded[-200:]}")
                else:
                    start_pos = start_idx + len(self.template_ids)
                    labels[i, :start_pos] = -100
                    self.found_count += 1

            if (self.found_count + self.not_found_count) % 100 == 0:
                print(f"Template found: {self.found_count}, not found: {self.not_found_count}")

            batch["labels"] = labels
            return batch

        @staticmethod
        def _rfind_subsequence(seq: List[int], sub: List[int]) -> Optional[int]:
            if not sub or len(sub) > len(seq):
                return None
            for idx in range(len(seq) - len(sub), -1, -1):
                if seq[idx:idx + len(sub)] == sub:
                    return idx
            return None

    collator = LastAfterTemplateCollator(tokenizer=tokenizer, template='boxed{')


    trainer = SFTTrainer(
        model=model,
        # tokenizer=tokenizer,
        args=train_args,
        train_dataset=ds,

        data_collator=collator,
        # max_seq_length=args.max_seq_length,
        # packing=False,
        # Pass messages directly - SFTTrainer will handle chat template and masking
    )

    print("Starting SFT training...")
    trainer.train()

  
    print(f"Saving to {args.output_dir}")
    # trainer.save_model(args.output_dir)
    # tokenizer.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main(4)
    # for depth in range(0, 6):
    #     main(depth)


