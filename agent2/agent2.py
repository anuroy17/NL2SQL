#!/usr/bin/env python3
import json
import argparse
import random
import re
import time
from typing import List, Dict, Tuple, Optional
import sqlparse
from sqlparse.sql import IdentifierList, Identifier, Parenthesis, Token
from sqlparse.tokens import Keyword, DML, Whitespace, Punctuation, Name
from typing import List
from tqdm import tqdm

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_community.llms import Ollama

OLLAMA_MODEL = "phi3_q"
TABLES_JSON_PATH = "/Users/anushkaroy17/ReSQL/spider_dataset/tables.json"
DEV_JSON_PATH = "/Users/anushkaroy17/ReSQL/spider_dataset/dev.json"
TRAIN_JSON_PATH = "/Users/anushkaroy17/ReSQL/spider_dataset/train_spider.json"
PREDICTIONS_OUTPUT = "agent_o_predictions.json"
PROMPT_OUTPUT = "agent_o_prompt.txt"
BUILDRESULTS_OUTPUT = "agent_o_buildresults.txt"
NUM_FEW_SHOT = 0
SINGLE_MODE_COUNT = 5
MAX_ATTEMPTS = 2 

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

def parse_llm_output_for_sql_and_meta(output: str) -> Tuple[str, Dict]:
    meta = {"mapping": {}, "confidence": None, "notes": ""}
    out = (output or "").strip()

    sql_block = re.search(r"```sql\s*(.*?)(?:```|$)", out, re.S | re.I)
    if sql_block:
        sql = sql_block.group(1).strip()
    else:
        select_match = re.search(r"(SELECT[\s\S]*?;)", out, re.I)
        if select_match:
            sql = select_match.group(1).strip()
        else:
            m = re.search(r"(SQL:|Observation:)([\s\S]*)", out, re.I)
            sql = m.group(2).strip() if m else out

    sql = sql.strip()
    if sql and not sql.strip().endswith(";"):
        sql = sql.strip() + ";"

    json_map = re.search(r"Mapping:\s*(```json)?\s*(\{.*?\})(\s*```)?", out, re.S | re.I)
    if json_map:
        try:
            meta["mapping"] = json.loads(json_map.group(2))
        except Exception:
            meta["notes"] += "Could not parse JSON mapping. "
    else:
        map_lines = re.findall(r"([A-Za-z0-9_]+)\s*->\s*\[([^\]]+)\]", out)
        if map_lines:
            mapping = {}
            for tbl, cols in map_lines:
                cols_parsed = [c.strip().strip("'\"") for c in cols.split(",")]
                mapping[tbl] = cols_parsed
            meta["mapping"] = mapping

    conf_match = re.search(r"Confidence\s*[:=]\s*([0-9]*\.?[0-9]+)", out, re.I)
    if conf_match:
        try:
            meta["confidence"] = float(conf_match.group(1))
        except:
            meta["confidence"] = None

    conf_word = re.search(r"Confidence\s*[:=]\s*(high|medium|low)", out, re.I)
    if conf_word and meta["confidence"] is None:
        word = conf_word.group(1).lower()
        meta["confidence"] = {"low": 0.2, "medium": 0.6, "high": 0.9}.get(word, None)

    return sql, meta

def syntactic_checks(sql: str) -> Tuple[bool, List[str]]:
    issues = []
    if not sql or not sql.strip().lower().startswith("select"):
        issues.append("Query doesn't start with SELECT or is empty.")
    if sql.count("(") != sql.count(")"):
        issues.append("Unbalanced parentheses.")
    forbidden = ["drop ", "delete ", "update ", "truncate ", "alter "]
    for kw in forbidden:
        if re.search(r"\b" + re.escape(kw.strip()) + r"\b", sql, re.I):
            issues.append(f"Forbidden keyword used: {kw.strip().upper()}")
    if not sql.strip().endswith(";"):
        issues.append("SQL doesn't end with a semicolon.")
    return (len(issues) == 0), issues

def _extract_id_name(identifier: Identifier) -> str:
    name = identifier.get_real_name() or identifier.get_name() or identifier.value
    name = name.split(".")[-1]
    return name

def _is_subselect(token: Token) -> bool:
    return isinstance(token, Parenthesis) and any(t.ttype is DML and t.value.upper() == "SELECT" for t in token.tokens)

def extract_tables_from_sql(sql: str) -> List[str]:

    if not isinstance(sql, str) or not sql.strip():
        return []

    sql = sql.replace("\u200b", "").replace("\ufeff", "").strip()

    statements = sqlparse.parse(sql)

    tables = []
    seen = set()

    for stmt in statements:
        tokens = list(stmt.tokens)
        for idx, token in enumerate(tokens):
            if token.ttype is Keyword and token.value.upper() in ("FROM", "JOIN"):
                j = idx + 1
                while j < len(tokens) and (tokens[j].ttype is Whitespace or tokens[j].ttype is Punctuation):
                    j += 1
                if j >= len(tokens):
                    continue
                next_tok = tokens[j]

                if _is_subselect(next_tok):
                    continue

                if isinstance(next_tok, IdentifierList):
                    for identifier in next_tok.get_identifiers():
                        if isinstance(identifier, Identifier):
                            name = _extract_id_name(identifier)
                        else:
                            # fallback for bare names
                            name = identifier.value
                        name = name.strip().strip("`\"'").lower()
                        if name and name not in seen:
                            seen.add(name)
                            tables.append(name)

                elif isinstance(next_tok, Identifier):
                    name = _extract_id_name(next_tok).strip().strip("`\"'").lower()
                    if name and name not in seen:
                        seen.add(name)
                        tables.append(name)

                else:
                    val = next_tok.value
                    val_clean = val.split()[0].strip().strip("`\"'").split(".")[-1].lower()
                    if val_clean and val_clean not in seen:
                        seen.add(val_clean)
                        tables.append(val_clean)

            elif isinstance(token, Identifier):
                continue

    return tables

def extract_selected_columns(sql: str) -> List[str]:
    m = re.search(r"\bSELECT\s+(.*?)\s+\bFROM\b", sql, re.I | re.S)
    if not m:
        return []
    cols_str = m.group(1)
    parts = []
    depth = 0
    current = ""
    for ch in cols_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current.strip())
    return parts

def validate_sql_against_schema(sql: str, schema: dict) -> Tuple[bool, List[str], Dict]:
    issues = []
    mapping = {}
    table_names = [t.lower() for t in schema.get("table_names") or schema.get("table_names_original") or []]
    column_tuples = schema.get("column_names") or schema.get("column_names_original") or []
    table_to_cols = {}
    for idx, tbl in enumerate(table_names):
        cols = [col for (tidx, col) in column_tuples if tidx == idx]
        table_to_cols[tbl.lower()] = [c.lower() for c in cols]

    used_tables = extract_tables_from_sql(sql)
    if not used_tables:
        issues.append("No tables detected in SQL (couldn't parse FROM/JOIN).")
    else:
        for ut in used_tables:
            if ut.lower() not in table_to_cols:
                issues.append(f"Referenced table '{ut}' not in schema.")
    sel_cols = extract_selected_columns(sql)
    for exp in sel_cols:
        q = re.search(r"([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)", exp)
        if q:
            tbl, col = q.group(1).lower(), q.group(2).lower()
            if tbl in table_to_cols:
                if col not in table_to_cols[tbl]:
                    issues.append(f"Column '{col}' not found in table '{tbl}'.")
                mapping.setdefault(tbl, []).append(col)
            else:
                mapping.setdefault(tbl, []).append(col)
        else:
            col = re.sub(r"(?i)\s+AS\s+.*", "", exp).strip()
            if re.search(r"[\(\)\*\+\/\-]", col):
                continue
            col_name = col.split()[-1].strip()
            col_name = col_name.strip('"').strip("'")
            if "." in col_name:
                c = col_name.split(".")[-1].lower()
            else:
                c = col_name.lower()
            matches = [t for t, cols in table_to_cols.items() if c in cols]
            if not matches:
                if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", c):
                    issues.append(f"Unqualified column '{c}' not found in any table.")
            else:
                for t in matches:
                    mapping.setdefault(t, []).append(c)

    is_ok = len(issues) == 0
    mapping = {k: sorted(list(set(v))) for k, v in mapping.items()}
    return is_ok, issues, mapping

PROPOSER_PROMPT = """You are a SQL expert. Use ONLY the provided schema and examples to generate SQL.

Few-shot examples:
{few_shot_block}

Schema:
{schema_str}

Question:
{question}

Instructions:
1) Generate a single SQL query that answers the question, using only tables and columns from the schema.
2) Output exactly in this format (use a ```sql``` block for the SQL):
```sql
<SQL query>;

Mapping: Provide a JSON mapping of table -> [columns used] under a line beginning with "Mapping:" (valid JSON).
Confidence: Provide a numeric confidence between 0.0 and 1.0 under a line "Confidence: <number>".
If you are unsure, prefer lower confidence.

Now produce the SQL, Mapping JSON, and Confidence.
"""

VALIDATOR_PROMPT = """You are a SQL validator.

Schema:
{schema_str}

Proposed SQL (in sql block) and mapping/confidence:
{proposed_block}

Tasks:

Perform syntactic and schema checks (SELECT start, balanced parentheses, forbidden keywords, referenced tables/columns present).

Return concise, actionable feedback. If the SQL seems valid, return a short acceptance statement containing the word "ACCEPT". If invalid, provide clear feedback lines listing the problems to fix.

Answer inline as plain text. The orchestrator also performs independent checks.
"""

def make_runnable(llm, prompt_template: str, input_vars: List[str]) -> RunnableSequence:
    prompt = PromptTemplate(template=prompt_template, input_variables=input_vars)
    return RunnableSequence(prompt | llm)

def normalize_sql_spaces(sql: str) -> str:
    if not isinstance(sql, str):
        return ""
    # Replace all newlines, tabs, and carriage returns with spaces
    cleaned = sql.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    # Collapse multiple spaces into one
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()

#this is orchestration of agent a and b
def orchestrate_for_item(idx: int, item: dict, schema: dict, proposer_r: RunnableSequence, validator_r: RunnableSequence, few_shot_block: str) -> dict:
    question = item.get('question', '')
    gold_sql = item.get('query', '') or item.get('sql', '')


    schema_str = format_schema(schema)
    attempts = []
    final_decision = "REJECT"
    final_predicted_sql = ""
    t0 = time.time()

    current_few_shot = few_shot_block

    for attempt in range(1, MAX_ATTEMPTS + 1):
        proposer_inputs = {
            "few_shot_block": current_few_shot,
            "schema_str": schema_str,
            "question": question
        }
        proposer_out_obj = proposer_r.invoke(proposer_inputs)
        proposer_out = str(proposer_out_obj or "")
        predicted_sql, meta = parse_llm_output_for_sql_and_meta(proposer_out)
        mapping = meta.get("mapping", {})
        confidence = meta.get("confidence", None)

        proposer_record = {
            "attempt": attempt,
            "proposer_raw": proposer_out,
            "predicted_sql": predicted_sql,
            "mapping": mapping,
            "confidence": confidence
        }

        proposed_block = f"```sql\n{predicted_sql}\n```\n\nMapping: {json.dumps(mapping)}\nConfidence: {confidence}\n"

        validator_inputs = {"schema_str": schema_str, "proposed_block": proposed_block}
        validator_out_obj = validator_r.invoke(validator_inputs)
        validator_out = str(validator_out_obj or "")

        syn_ok, syn_issues = syntactic_checks(predicted_sql)
        schema_ok, schema_issues, local_mapping = validate_sql_against_schema(predicted_sql, schema)

        issues = []
        feedback_for_proposer = ""
        decision = "REJECT"

        if re.search(r"\bACCEPT\b", validator_out, re.I) and syn_ok and schema_ok:
            decision = "ACCEPT"
            feedback_for_proposer = "Accepted by validator and local checks."
        else:
            if not syn_ok:
                issues.extend(syn_issues)
            if not schema_ok:
                issues.extend(schema_issues)
            feedback_text = validator_out.strip()
            if feedback_text:
                feedback_for_proposer = f"Validator feedback: {feedback_text}"
            if issues:
                feedback_for_proposer = (feedback_for_proposer + "\n" if feedback_for_proposer else "") + "Local issues: " + "; ".join(issues)

        attempt_record = {
            "attempt": attempt,
            "proposer": proposer_record,
            "validator_raw": validator_out,
            "validator_decision": decision,
            "validator_issues": issues,
            "validator_feedback": feedback_for_proposer,
            "local_schema_check_mapping": local_mapping
        }

        attempts.append(attempt_record)

        if decision == "ACCEPT":
            final_decision = "ACCEPT"
            final_predicted_sql = (predicted_sql)
            break
        else:
            if attempt == MAX_ATTEMPTS:
                final_decision = "REJECT"
                final_predicted_sql = (predicted_sql)
                break
            refine_note = f"# REFINE_ATTEMPT_{attempt}: {feedback_for_proposer}"
            current_few_shot = current_few_shot + "\n\n" + refine_note

    t1 = time.time()
    return {
        "index": idx,
        "db_id": item.get("db_id"),
        "question": question,
        "gold_sql": gold_sql,
        "final_decision": final_decision,
        "final_predicted_sql": normalize_sql_spaces(final_predicted_sql),
        "attempts": attempts,
        "need_user": False,
        "total_time": t1 - t0
    }
def main():
    global NUM_FEW_SHOT, SINGLE_MODE_COUNT, MAX_ATTEMPTS

    parser = argparse.ArgumentParser()
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--fewshot", type=int)
    parser.add_argument("--max_attempts", type=int, default=MAX_ATTEMPTS)
    args = parser.parse_args()
    if args.fewshot is not None:
        NUM_FEW_SHOT = args.fewshot
    if args.max_attempts:
        MAX_ATTEMPTS = args.max_attempts

    tables = load_json(TABLES_JSON_PATH)
    dev_data = load_json(DEV_JSON_PATH)
    train_data = load_json(TRAIN_JSON_PATH)
    llm = Ollama(model=OLLAMA_MODEL, temperature=0.0)

    few_shot_block = build_few_shot_examples(train_data, tables, NUM_FEW_SHOT)

    proposer_r = make_runnable(llm, PROPOSER_PROMPT, ["few_shot_block", "schema_str", "question"])
    validator_r = make_runnable(llm, VALIDATOR_PROMPT, ["schema_str", "proposed_block"])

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
        schema = get_schema_for_db(db_id, tables)
        if not schema:
            continue

        orchestration_result = orchestrate_for_item(idx, item, schema, proposer_r, validator_r, few_shot_block)

        results.append(orchestration_result)
        prompts.append({
            "index": idx,
            "question": item.get("question", ""),
            "schema": format_schema(schema),
            "few_shot": few_shot_block
        })

        timing_records.append({
            "index": idx,
            "db_id": db_id,
            "total_time": orchestration_result.get("total_time")
        })

    with open(PREDICTIONS_OUTPUT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(PROMPT_OUTPUT, 'w', encoding='utf-8') as f:
        for p in prompts:
            f.write(f"=== Example {p['index']} ===\n")
            f.write("Question:\n")
            f.write(p['question'] + "\n\n")
            f.write("Schema:\n")
            f.write(p['schema'] + "\n\n")
            f.write("Few-shot:\n")
            f.write(p['few_shot'] + "\n\n\n")

    with open(BUILDRESULTS_OUTPUT, 'w', encoding='utf-8') as f:
        json.dump(timing_records, f, indent=2)

    print(f"Results saved to {PREDICTIONS_OUTPUT}")
if __name__ == "__main__":
    main()  