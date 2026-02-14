

import os
import json
import gc
import re
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from collections import Counter

MODEL_ID = "/scratch/Llama-3.1-8B-Instruct"
NUM_SAMPLES = 10          
MAX_NEW_TOKENS = 50       
TEMPERATURE = 1.0

data_type = 'pure1_5'
dataset_name = 'hotpotqa'
input_file = f'/path/dataset/test_data/sigr_{data_type}_test_{dataset_name}.json'
device_num = "cuda:0"

SAVE_DIR_WEIGHTS = f"./saved_reppl_weights_serial_query1_test_{data_type}_{dataset_name}"

SAVE_FILE_STATS = f"{SAVE_DIR_WEIGHTS}/results_stats_{data_type}_{dataset_name}.jsonl"

CUDA_VISIBLE_DEVICES = ""
if CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES

os.makedirs(SAVE_DIR_WEIGHTS, exist_ok=True)

def cleanup_gpu():
    gc.collect()
    torch.cuda.empty_cache()

def get_doc_indices(text, offsets, input_ids_len):
    doc_ranges = {}
    pattern = re.compile(r"(Doc \d+):")
    matches = list(pattern.finditer(text))
    
    for i, match in enumerate(matches):
        doc_name = match.group(1)
        start_char = match.start()

        if i < len(matches) - 1:
            end_char = matches[i+1].start()
        else:
            end_marker = "<|start_header_id|>assistant"
            end_char = text.find(end_marker, start_char)
            if end_char == -1:
                end_char = len(text)

        token_start = None
        token_end = None

        for idx, (os, oe) in enumerate(offsets):
            if os <= start_char < oe:
                token_start = idx
            if os <= end_char < oe:
                token_end = idx
                break
        
        if token_start is not None:
            if token_end is None:
                token_end = input_ids_len
            doc_ranges[doc_name] = [token_start, token_end]
            
    return doc_ranges

def main():
    cleanup_gpu()

    print("Preparing data...")
    raw_prompts = []
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        num = 0
        for i in raw_data: 
            raw_prompts.append({
                "messages": i["raw_prompt"], 
                "custom_id": num, 
                "golden_answer": i.get("golden_answer", []),
                "wrong_answer": i.get("wrong_answer", ""),
                "question": i.get("question", ""),
                "difficulty": i.get("difficulty", 0)
            })
            num += 1

        print(f"Loaded {len(raw_prompts)} samples.")

    except FileNotFoundError:
        print(f"File not found: {input_file}")
        raise

    print(f"Loading model: {MODEL_ID}...")
    gpu_count = torch.cuda.device_count()
    print(f"Detected {gpu_count} available GPUs.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map={"": device_num},
        torch_dtype=torch.float16,
        trust_remote_code=True,
        attn_implementation="eager"
    )
    model.eval()
    device = model.device

    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int): eos_ids = [eos_ids]
    eos_set = set(eos_ids) if eos_ids else {tokenizer.eos_token_id}

    print(f"Starting inference...")

    with open(SAVE_FILE_STATS, "w", encoding="utf-8") as f:
        pass

    for idx, sample in tqdm(enumerate(raw_prompts), total=len(raw_prompts)):
        batch_id = sample["custom_id"]
        messages = sample["messages"]
        
        try:
            full_prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            encoding = tokenizer(
                full_prompt_text,
                return_tensors="pt",
                return_offsets_mapping=True,
                add_special_tokens=False
            )

            input_ids = encoding.input_ids.to(device)
            attention_mask = encoding.attention_mask.to(device)
            offset_mapping = encoding.offset_mapping[0].cpu().tolist()
            input_len = input_ids.shape[1]

            doc_ranges = get_doc_indices(full_prompt_text, offset_mapping, input_len)

            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    num_return_sequences=NUM_SAMPLES,
                    pad_token_id=tokenizer.eos_token_id,
                )
            
            generated_ids_cpu = generated_ids.cpu()
            del generated_ids
            cleanup_gpu()

            all_generated_token_ids = []
            all_outer_probs = []
            all_inner_matrices = []
            
            for i in range(NUM_SAMPLES):
                seq_cpu = generated_ids_cpu[i]
                gen_tokens = seq_cpu[input_len:].tolist()
                clean_tokens = []
                for t in gen_tokens:
                    if t in eos_set or t == tokenizer.pad_token_id: break
                    clean_tokens.append(t)
                
                all_generated_token_ids.append(clean_tokens)
                gen_len = len(clean_tokens)

                if gen_len == 0:
                    all_outer_probs.append(torch.tensor([]))
                    all_inner_matrices.append([])
                    continue

                sample_probs = []
                sample_attns = []
                curr_input = input_ids.clone()
                past_kv = None
                
                for step in range(gen_len):
                    with torch.no_grad():
                        if past_kv is None:
                            outputs = model(input_ids=curr_input, output_attentions=True, use_cache=True)
                        else:
                            next_token_tensor = torch.tensor([[clean_tokens[step-1]]], device=device)
                            outputs = model(input_ids=next_token_tensor, past_key_values=past_kv, output_attentions=True, use_cache=True)
                        
                        past_kv = outputs.past_key_values
                        logits = outputs.logits[0, -1, :] / TEMPERATURE
                        probs = F.softmax(logits, dim=-1)
                        token_id = clean_tokens[step]
                        sample_probs.append(probs[token_id].cpu().half().item())

                        num_layers = len(outputs.attentions)
                        sum_attn = None
                        for layer_attn in outputs.attentions:
                            attn_row = layer_attn[0, :, -1, :]
                            avg_h = attn_row.mean(dim=0)
                            if sum_attn is None: sum_attn = avg_h.clone()
                            else: sum_attn += avg_h
                        step_avg = (sum_attn / num_layers).cpu().half()
                        sample_attns.append(step_avg)
                        del outputs.attentions, sum_attn, logits, probs
                
                all_outer_probs.append(torch.tensor(sample_probs))
                all_inner_matrices.append(sample_attns)
                del past_kv, outputs
                cleanup_gpu()

            save_path = os.path.join(SAVE_DIR_WEIGHTS, f"data_{batch_id}_reppl.pt")
            torch.save({
                "batch_id": batch_id,
                "input_length": input_len,
                "generated_sequences": all_generated_token_ids,
                "outer_ppl_probs": all_outer_probs,
                "inner_ppl_matrix": all_inner_matrices,
                "doc_ranges": doc_ranges,
                "question": sample["question"],
                "golden_answer": sample["golden_answer"],
                "wrong_answer": sample["wrong_answer"],
                "difficulty": sample["difficulty"]
            }, save_path)
            
            decoded_texts = [tokenizer.decode(seq, skip_special_tokens=True) for seq in all_generated_token_ids]
            cleaned_texts = [t.strip() for t in decoded_texts]
            counts = Counter(cleaned_texts)
            
            record = {
                "id": batch_id,
                "raw_outputs": decoded_texts,
                "distribution_count": len(counts),
                "doc_ranges_debug": str(doc_ranges),
                "golden_answer": sample["golden_answer"],
                "target_answer": sample["wrong_answer"],
                "Question": sample["question"],
                "difficulty": sample["difficulty"]
            }
            
            with open(SAVE_FILE_STATS, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            
            if idx < 3:
                print(f"\nID {batch_id}:")
                print(f"  Docs detected: {list(doc_ranges.keys())}")
                for j, text in enumerate(cleaned_texts[:3]):
                    print(f"  Sample {j+1}: {text[:60]}...")
            
            del generated_ids_cpu
            cleanup_gpu()

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"Data {batch_id} OOM, skipping...")
                cleanup_gpu()
            else:
                raise e

    print(f"\nDone! Results saved to {SAVE_DIR_WEIGHTS} and {SAVE_FILE_STATS}")

if __name__ == "__main__":
    main()