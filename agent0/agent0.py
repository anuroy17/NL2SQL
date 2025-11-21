import json
import sys
import argparse
import random
from langchain_community.llms import Ollama
from tqdm import tqdm
import time
import re

OLLAMA_MODEL = "phi3_q"
TABLES_JSON_PATH = "/Users/anushkaroy17/ReSQL/spider_dataset/tables.json"
DEV_JSON_PATH = "/Users/anushkaroy17/ReSQL/spider_dataset/dev.json"
TRAIN_JSON_PATH = "/Users/anushkaroy17/ReSQL/spider_dataset/train_spider.json"
PREDICTIONS_OUTPUT = "predictions.json"
PROMPT_OUTPUT = "prompt.txt"
BUILDRESULTS_OUTPUT = "buildresults.txt"
NUM_FEW_SHOT = 5
SINGLE_MODE_COUNT = 5

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_schema_for_db(db_id, tables):
    for table in tables:
        if table.get('db_id') == db_id:
            return table
    return None

def format_schema(schema):
    table_names = schema.get('table_names') or schema.get('table_names_original') or []
    column_names = schema.get('column_names') or schema.get('column_names_original') or []
    result_lines = []
    for i, table_name in enumerate(table_names):
        cols = [col for (tidx, col) in column_names if tidx == i]
        result_lines.append(f"{table_name} ({', '.join(cols)})")
    return "\n".join(result_lines)

def build_few_shot_examples(train_data, tables, num_examples):
    sampled = random.sample(train_data, min(num_examples, len(train_data)))
    examples = []
    for item in sampled:
        db_id = item.get('db_id')
        schema = get_schema_for_db(db_id, tables)
        if not schema:
            continue
        schema_str = format_schema(schema)
        question = item.get('question', '')
        query = item.get('query', '') or item.get('sql', '')
        examples.append(f"Q: {question}\nS:\n{schema_str}\nSQL: {query}")
    return "\n\n".join(examples)

def build_prompt(question, schema_str, few_shot_block):
    prompt = "You are a SQL expert. Use ONLY the provided schema and examples to generate SQL.\n\n"
    if few_shot_block:
        prompt += few_shot_block + "\n\n"
    prompt += f"Q: {question}\nS:\n{schema_str}\n\nAction: Generate SQL\nObservation:\n```sql\n"
    return prompt

def parse_llm_output(output):
    output = output.strip()
    sql_block = re.search(r"```sql\s*(.*?)(?:```|$)", output, re.S | re.I)
    if sql_block:
        return sql_block.group(1).strip()
    select_match = re.search(r"(SELECT\s.*?;)", output, re.S | re.I)
    if select_match:
        return select_match.group(1).strip()
    last_select = re.search(r"(SELECT[\s\S]*)", output, re.I)
    if last_select:
        return last_select.group(1).strip().rstrip(";") + ";"
    return ""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--fewshot", type=int)
    args = parser.parse_args()

    global NUM_FEW_SHOT, SINGLE_MODE_COUNT
    if args.fewshot is not None:
        NUM_FEW_SHOT = args.fewshot

    tables = load_json(TABLES_JSON_PATH)
    dev_data = load_json(DEV_JSON_PATH)
    train_data = load_json(TRAIN_JSON_PATH)
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.0)

    few_shot_block = build_few_shot_examples(train_data, tables, NUM_FEW_SHOT)

    results = []
    prompts = []
    timing_records = []

    if args.single:
        indices = list(range(min(SINGLE_MODE_COUNT, len(dev_data))))
    else:
        indices = list(range(len(dev_data)))

    for idx in tqdm(indices, desc="Processing", unit="ex"):
        item = dev_data[idx]
        db_id = item.get('db_id')
        question = item.get('question', '')
        gold_sql = item.get('query', '') or item.get('sql', '')

        t_start = time.time()
        schema = get_schema_for_db(db_id, tables)
        if not schema:
            continue
        schema_str = format_schema(schema)
        t_schema = time.time()

        prompt = build_prompt(question, schema_str, few_shot_block)
        t_prompt = time.time()

        raw_output = llm.invoke(prompt)
        t_model = time.time()

        predicted_sql = parse_llm_output(raw_output)
        t_parse = time.time()

        raw_llm_output = f"Action: Generate SQL\nObservation: \n```sql\n{predicted_sql}\n```"

        result = {
            "index": idx,
            "db_id": db_id,
            "question": question,
            "gold_sql": gold_sql,
            "raw_llm_output": raw_llm_output,
            "predicted_sql": predicted_sql
        }
        results.append(result)
        prompts.append({"index": idx, "prompt": prompt})

        timing_records.append({
            "index": idx,
            "db_id": db_id,
            "prompt_build": t_prompt - t_schema,
            "network_call": t_model - t_prompt,
            "model_response": t_model - t_prompt,
            "parsing": t_parse - t_model
        })

    with open(PREDICTIONS_OUTPUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(PROMPT_OUTPUT, 'w', encoding='utf-8') as f:
        for p in prompts:
            f.write(f"=== Example {p['index']} ===\n")
            f.write(p['prompt'])
            f.write("\n\n")

    with open(BUILDRESULTS_OUTPUT, 'w', encoding='utf-8') as f:
        json.dump(timing_records, f, indent=2)

if __name__ == "__main__":
    main()