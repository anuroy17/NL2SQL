import json
import os
import re
import time
import argparse
import random
import numpy as np
import torch
from tqdm import tqdm
from langchain_community.llms import Ollama
from sentence_transformers import SentenceTransformer
from torch import nn

TABLES_JSON_PATH = "/Users/anushkaroy17/ReSQL/spider_dataset/tables.json"
DEV_JSON_PATH = "/Users/anushkaroy17/ReSQL/spider_dataset/dev.json"
PRECOMPUTED_EMB_PATH = "/Users/anushkaroy17/ReSQL/embed_mlp_model/embeddings.npz"
MLP_MODEL_PATH = "/Users/anushkaroy17/ReSQL/embed_mlp_model/mlp.pt"
PREDICTIONS_OUTPUT = "agent1_predictions.json"
PROMPT_OUTPUT = "agent1_prompt.txt"
BUILDRESULTS_OUTPUT = "agent1_buildresults.txt"
RETRY_OUTPUT = "agent1_retry.txt"
OLLAMA_MODEL = "phi3_q"
SINGLE_MODE_COUNT = 5
CONF_THRESHOLD = 0.80
MAX_ATTEMPTS = 2

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def get_schema_for_db(db_id, tables):
    for table in tables:
        if table.get("db_id") == db_id:
            return table
    return None

def format_schema(schema):
    table_names = schema.get("table_names") or schema.get("table_names_original") or []
    column_names = schema.get("column_names") or schema.get("column_names_original") or []
    lines = []
    for i, table_name in enumerate(table_names):
        cols = [col for (tidx, col) in column_names if tidx == i]
        lines.append(f"{table_name} ({', '.join(cols)})")
    return "\n".join(lines)

def build_zero_shot_prompt(question, schema_str, attempt_index):
    p = "You are a SQL expert. Use ONLY the provided schema. Generate a single valid SQL query. Do not use table or column aliases. Do not add tables or joins that are not necessary. Use only the tables present in the provided schema for this database. Keep the SQL concise and syntactically correct.\n\n"
    if attempt_index > 0:
        p += f"This is retry attempt {attempt_index+1}. Generate an alternative SQL that avoids unnecessary joins and aliases. If you changed nothing, try a different but correct formulation.\n\n"
    p += f"Q: {question}\nS:\n{schema_str}\n\nSQL:\n"
    return p

def parse_llm_output(output):
    out = output.strip()
    m = re.search(r"```sql\s*(.*?)(?:```|$)", out, re.S | re.I)
    if m:
        s = m.group(1).strip()
        if s and not s.endswith(";"):
            s = s + ";"
        return s
    m2 = re.search(r"(SELECT[\s\S]*;)", out, re.I)
    if m2:
        return m2.group(1).strip()
    m3 = re.search(r"(SELECT[\s\S]*)", out, re.I)
    if m3:
        txt = m3.group(1).strip()
        if not txt.endswith(";"):
            txt = txt + ";"
        return txt
    return out

class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64,1),
            nn.Sigmoid()
        )
    def forward(self,x):
        return self.net(x).squeeze(-1)

def load_pretrained_encoder_and_model(emb_path, mlp_path):
    enc_name = None
    if os.path.exists(emb_path):
        npz = np.load(emb_path, allow_pickle=True)
        if "encoder_name" in npz:
            enc_name = npz["encoder_name"]
            if isinstance(enc_name, np.ndarray):
                try:
                    enc_name = enc_name.tolist()
                except:
                    enc_name = str(enc_name)
            if isinstance(enc_name, bytes):
                enc_name = enc_name.decode()
            if isinstance(enc_name, list):
                enc_name = enc_name[0]
    if not enc_name:
        enc_name = "sentence-transformers/all-mpnet-base-v2"
    encoder = SentenceTransformer(enc_name)
    ckpt = torch.load(mlp_path, map_location="cpu")
    input_dim = ckpt.get("input_dim")
    model = MLP(input_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return encoder, model

def score_pair(encoder, model, question, sql):
    q_emb = encoder.encode([question], convert_to_numpy=True)
    s_emb = encoder.encode([sql], convert_to_numpy=True)
    x = np.concatenate([q_emb, s_emb], axis=1).astype(np.float32)
    xt = torch.from_numpy(x)
    with torch.no_grad():
        p = model(xt).cpu().numpy()[0].item()
    return float(p)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--threshold", type=float, default=CONF_THRESHOLD)
    parser.add_argument("--emb", type=str, default=PRECOMPUTED_EMB_PATH)
    parser.add_argument("--mlp", type=str, default=MLP_MODEL_PATH)
    args = parser.parse_args()

    tables = load_json(TABLES_JSON_PATH)
    dev_data = load_json(DEV_JSON_PATH)
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.0)
    encoder, classifier = load_pretrained_encoder_and_model(args.emb, args.mlp)

    results = []
    prompts_log = []
    timing_records = []
    retries = []

    if args.single:
        indices = list(range(min(SINGLE_MODE_COUNT, len(dev_data))))
    else:
        indices = list(range(len(dev_data)))

    for idx in tqdm(indices, desc="Processing", unit="ex"):
        item = dev_data[idx]
        question = item.get("question","")
        db_id = item.get("db_id")
        gold_sql = item.get("query","") or item.get("sql","")

        t0 = time.time()
        schema = get_schema_for_db(db_id, tables)
        if not schema:
            continue

        schema_str = format_schema(schema)
        t_schema = time.time()

        attempt = 0
        accepted_sql = None
        raw_attempts = []
        confidences = []
        prompts_for_attempts = []

        while attempt < MAX_ATTEMPTS and accepted_sql is None:
            prompt = build_zero_shot_prompt(question, schema_str, attempt)
            prompts_for_attempts.append(prompt)

            raw_output = llm.invoke(prompt)
            predicted_sql = parse_llm_output(raw_output)

            conf = score_pair(encoder, classifier, question, predicted_sql)

            raw_attempts.append({
                "attempt": attempt+1,
                "raw_output": raw_output,
                "predicted_sql": predicted_sql,
                "confidence": conf
            })

            confidences.append(conf)

            if conf >= args.threshold:
                accepted_sql = predicted_sql
            else:
                attempt += 1
                if attempt < MAX_ATTEMPTS:
                    continue
                else:
                    accepted_sql = predicted_sql

        accepted_sql = accepted_sql.replace("\n", " ").strip()

        t_end = time.time()

        results.append({
            "index": idx,
            "db_id": db_id,
            "question": question,
            "gold_sql": gold_sql,
            "raw_llm_output": raw_attempts,
            "predicted_sql": accepted_sql,
            "final_confidence": confidences[-1] if confidences else None,
            "attempts": len(raw_attempts)
        })

        prompts_log.append({
            "index": idx,
            "prompts": prompts_for_attempts,
            "raw_attempts": raw_attempts
        })

        timing_records.append({
            "index": idx,
            "db_id": db_id,
            "schema_time": t_schema - t0,
            "total_time": t_end - t0
        })

        if len(raw_attempts) > 1:
            retries.append({
                "index": idx,
                "db_id": db_id,
                "question": question,
                "attempts": raw_attempts
            })

    with open(PREDICTIONS_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(PROMPT_OUTPUT, "w", encoding="utf-8") as f:
        for p in prompts_log:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    with open(BUILDRESULTS_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(timing_records, f, indent=2)

    with open(RETRY_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(retries, f, indent=2)

if __name__ == "__main__":
    main()
