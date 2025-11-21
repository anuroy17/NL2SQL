import json
import sqlite3
import os
import re
import pandas as pd
from tqdm import tqdm
import sqlparse
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

SPIDER_DB_DIR = "/Users/anushkaroy17/ReSQL/database"
PREDICTIONS_PATH = "/Users/anushkaroy17/ReSQL/agent_o/agent_o_predictions.json"

def normalize_sql(query):
    if not isinstance(query, str):
        return ""
    q = query.replace('\n', ' ')
    q = q.lower()
    q = re.sub(r'\s+', ' ', q).strip()
    q = q.replace('"', "'").replace('`', "'")
    if q.endswith(';'):
        q = q[:-1]
    return q

def run_query(db_path, query):
    if not os.path.exists(db_path):
        return {"status": "error", "error_message": f"Database not found: {db_path}"}
    try:
        q = query if isinstance(query, str) else ""
        q = q.strip()
        if q.endswith(';'):
            q = q[:-1]
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(q)
            results = cursor.fetchall()
            return {"status": "success", "results": results}
    except sqlite3.Error as e:
        return {"status": "error", "error_message": str(e)}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}

def compare_results(gold_rows, pred_rows, gold_query):
    has_order_by = 'order by' in (gold_query or "").lower()
    if has_order_by:
        return gold_rows == pred_rows
    try:
        return set(gold_rows) == set(pred_rows)
    except TypeError:
        if len(gold_rows) != len(pred_rows):
            return False
        gold_sorted = sorted([str(r) for r in gold_rows])
        pred_sorted = sorted([str(r) for r in pred_rows])
        return gold_sorted == pred_sorted

_select_re = re.compile(r'select\s+(.*?)\s+from\s', re.IGNORECASE | re.DOTALL)
_from_re = re.compile(r'from\s+(.*?)(?:\s+where|\s+group by|\s+order by|\s+limit|\s+join|$)', re.IGNORECASE | re.DOTALL)
_where_re = re.compile(r'where\s+(.*?)(?:\s+group by|\s+order by|\s+limit|$)', re.IGNORECASE | re.DOTALL)
_group_re = re.compile(r'group by\s+(.*?)(?:\s+order by|\s+limit|$)', re.IGNORECASE | re.DOTALL)
_order_re = re.compile(r'order by\s+(.*?)(?:\s+limit|$)', re.IGNORECASE | re.DOTALL)
_join_re = re.compile(r'join\s+([a-zA-Z0-9_\.]+)', re.IGNORECASE)
_subquery_re = re.compile(r'\(\s*select\s', re.IGNORECASE)

def extract_select_cols(sql):
    m = _select_re.search(sql)
    if not m:
        return []
    cols = m.group(1)
    parts = [c.strip() for c in re.split(r',\s*(?![^()]*\))', cols) if c.strip()]
    clean = []
    for p in parts:
        p = re.sub(r'\s+as\s+.*$', '', p)
        p = re.sub(r'\s+[^,\s]+$', '', p)
        p = p.strip()
        if p:
            clean.append(p)
    return clean

def extract_from_tables(sql):
    tables = []
    m = _from_re.search(sql)
    if m:
        fragment = m.group(1)
        parts = [p.strip() for p in re.split(r',\s*(?![^()]*\))', fragment) if p.strip()]
        for p in parts:
            p = re.split(r'\s+', p)[0]
            p = p.strip()
            if p:
                tables.append(p)
    joins = _join_re.findall(sql)
    for j in joins:
        j = j.split('.')[-1] if '.' in j else j
        if j and j not in tables:
            tables.append(j)
    return tables

def extract_where(sql):
    m = _where_re.search(sql)
    if not m:
        return ""
    return re.sub(r'\s+', ' ', m.group(1)).strip()

def extract_group_cols(sql):
    m = _group_re.search(sql)
    if not m:
        return []
    cols = m.group(1)
    parts = [c.strip() for c in cols.split(',') if c.strip()]
    return parts

def extract_order_cols(sql):
    m = _order_re.search(sql)
    if not m:
        return []
    cols = m.group(1)
    parts = [c.strip() for c in cols.split(',') if c.strip()]
    return parts

def has_join(sql):
    return bool(_join_re.search(sql))

def has_subquery(sql):
    return bool(_subquery_re.search(sql))

def classify_complexity(sql):
    sqln = normalize_sql(sql)
    joins = len(_join_re.findall(sqln))
    grp = 1 if _group_re.search(sqln) else 0
    order = 1 if _order_re.search(sqln) else 0
    where = 1 if _where_re.search(sqln) else 0
    subq = 1 if has_subquery(sqln) else 0
    features = joins + grp + order + where + subq
    if features == 0:
        return "Easy"
    if features == 1:
        return "Medium"
    if features == 2:
        return "Hard"
    return "Extra Hard"

def component_matches(gold_sql, pred_sql):
    goldn = normalize_sql(gold_sql)
    predn = normalize_sql(pred_sql)
    select_g = extract_select_cols(goldn)
    select_p = extract_select_cols(predn)
    select_ok = set(select_g) == set(select_p)

    from_g = extract_from_tables(goldn)
    from_p = extract_from_tables(predn)
    from_ok = set(from_g) == set(from_p)

    where_g = extract_where(goldn)
    where_p = extract_where(predn)
    where_ok = (where_g == where_p) if where_g else None

    joins_g = has_join(goldn)
    joins_p = has_join(predn)
    join_ok = None
    if joins_g:
        join_ok = joins_p and set(extract_from_tables(goldn)) == set(extract_from_tables(predn))

    group_g = extract_group_cols(goldn)
    group_p = extract_group_cols(predn)
    order_g = extract_order_cols(goldn)
    order_p = extract_order_cols(predn)
    group_order_ok = None
    if group_g or order_g:
        go_g = (tuple(group_g), tuple(order_g))
        go_p = (tuple(group_p), tuple(order_p))
        group_order_ok = go_g == go_p

    return {
        'select_ok': select_ok,
        'from_ok': from_ok,
        'where_ok': where_ok,
        'join_ok': join_ok,
        'group_order_ok': group_order_ok
    }

def main():
    print(f"Using database directory: {SPIDER_DB_DIR}")
    if not os.path.exists(SPIDER_DB_DIR):
        print(f"Error: Database directory not found at '{SPIDER_DB_DIR}'")
        return

    try:
        with open(PREDICTIONS_PATH, 'r', encoding='utf-8') as f:
            predictions_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: predictions.json not found at '{PREDICTIONS_PATH}'.")
        return
    except Exception as e:
        print(f"Failed to load predictions: {e}")
        return

    if not predictions_data:
        print("No data found in predictions.json.")
        return

    psr_count = 0
    em_count = 0
    exec_count = 0
    total_bleu = 0.0
    detailed_results = []
    chencherry_smoothing = SmoothingFunction().method1
    total_count = len(predictions_data)

    select_correct = 0
    from_correct = 0
    where_total = 0
    where_correct = 0
    join_total = 0
    join_correct = 0
    group_total = 0
    group_correct = 0

    complexity_buckets = {"Easy": {'count':0, 'em':0}, "Medium": {'count':0, 'em':0}, "Hard": {'count':0, 'em':0}, "Extra Hard": {'count':0, 'em':0}}

    for item in tqdm(predictions_data, desc="Evaluating all metrics"):
        db_id = item.get('db_id')
        gold_sql = item.get('gold_sql', '') or ''
        pred_sql = item.get('final_predicted_sql') or item.get('predicted_sql') or ''

        is_psr = 0
        is_em = 0
        bleu_score = 0.0
        is_exec = 0
        exec_error_log = ""

        if pred_sql:
            try:
                parsed = sqlparse.parse(pred_sql)
                if parsed and parsed[0].get_type() != 'UNKNOWN':
                    is_psr = 1
            except Exception:
                is_psr = 0

        norm_gold = normalize_sql(gold_sql)
        norm_pred = normalize_sql(pred_sql)
        if norm_gold and norm_gold == norm_pred:
            is_em = 1

        ref_toks = norm_gold.split()
        pred_toks = norm_pred.split()
        if pred_toks:
            try:
                bleu_score = sentence_bleu([ref_toks], pred_toks, smoothing_function=chencherry_smoothing)
            except Exception:
                bleu_score = 0.0

        if not db_id:
            exec_error_log = "Missing db_id in predictions.json"
        else:
            db_path = os.path.join(SPIDER_DB_DIR, db_id, f"{db_id}.sqlite")
            gold_res = run_query(db_path, gold_sql)
            pred_res = run_query(db_path, pred_sql)
            if gold_res.get("status") == "error":
                exec_error_log = f"GoldSQL_Error: {gold_res.get('error_message')}"
            elif pred_res.get("status") == "error":
                exec_error_log = f"PredSQL_Error: {pred_res.get('error_message')}"
            else:
                if compare_results(gold_res.get("results", []), pred_res.get("results", []), gold_sql):
                    is_exec = 1
                else:
                    exec_error_log = "Result_Mismatch"

        psr_count += is_psr
        em_count += is_em
        exec_count += is_exec
        total_bleu += bleu_score

        comps = component_matches(gold_sql, pred_sql)
        if comps['select_ok']:
            select_correct += 1
        if comps['from_ok']:
            from_correct += 1
        if comps['where_ok'] is not None:
            where_total += 1
            if comps['where_ok']:
                where_correct += 1
        if comps['join_ok'] is not None:
            join_total += 1
            if comps['join_ok']:
                join_correct += 1
        if comps['group_order_ok'] is not None:
            group_total += 1
            if comps['group_order_ok']:
                group_correct += 1

        complexity = classify_complexity(gold_sql)
        complexity_buckets[complexity]['count'] += 1
        if is_em:
            complexity_buckets[complexity]['em'] += 1

        detailed_results.append({
            'index': item.get('index'),
            'db_id': db_id,
            'question': item.get('question'),
            'gold_sql': gold_sql,
            'pred_sql': pred_sql,
            'is_parsing_success': is_psr,
            'is_exact_match': is_em,
            'is_execution_correct': is_exec,
            'bleu_score': bleu_score,
            'execution_error': exec_error_log,
            'select_ok': comps['select_ok'],
            'from_ok': comps['from_ok'],
            'where_ok': comps['where_ok'],
            'join_ok': comps['join_ok'],
            'group_order_ok': comps['group_order_ok'],
            'complexity': complexity
        })

    overall = {}
    if total_count > 0:
        overall['Exact Match Accuracy'] = em_count / total_count
        overall['Execution Accuracy'] = exec_count / total_count
        overall['Parsing Success Rate'] = psr_count / total_count
        overall['Average BLEU'] = total_bleu / total_count
    else:
        overall['Exact Match Accuracy'] = 0.0
        overall['Execution Accuracy'] = 0.0
        overall['Parsing Success Rate'] = 0.0
        overall['Average BLEU'] = 0.0

    overall['SELECT Clause Accuracy'] = select_correct / total_count if total_count else 0.0
    overall['FROM Clause Accuracy'] = from_correct / total_count if total_count else 0.0
    overall['WHERE Clause Accuracy'] = where_correct / where_total if where_total else 0.0
    overall['JOIN Accuracy'] = join_correct / join_total if join_total else 0.0
    overall['GROUP_BY_OR_ORDER_BY Accuracy'] = group_correct / group_total if group_total else 0.0

    complexity_summary = []
    for lvl in ["Easy", "Medium", "Hard", "Extra Hard"]:
        cnt = complexity_buckets[lvl]['count']
        ems = complexity_buckets[lvl]['em']
        pct = (ems / cnt) if cnt else 0.0
        complexity_summary.append({'level': lvl, 'count': cnt, 'exact_match_pct': pct * 100})

    df = pd.DataFrame(detailed_results)
    df.to_csv('all_metrics_results.csv', index=False)

    metrics = {
        'Metric': [
            'Exact Match Accuracy',
            'Execution Accuracy',
            'Parsing Success Rate',
            'BLEU Score',
            'SELECT Clause Accuracy',
            'FROM Clause Accuracy',
            'WHERE Clause Accuracy',
            'JOIN Accuracy',
            'GROUP_BY/ORDER_BY Accuracy'
        ],
        'Value': [
            f"{overall['Exact Match Accuracy']:.4f}",
            f"{overall['Execution Accuracy']:.4f}",
            f"{overall['Parsing Success Rate']:.4f}",
            f"{overall['Average BLEU']:.4f}",
            f"{overall['SELECT Clause Accuracy']:.4f}",
            f"{overall['FROM Clause Accuracy']:.4f}",
            f"{overall['WHERE Clause Accuracy']:.4f}",
            f"{overall['JOIN Accuracy']:.4f}",
            f"{overall['GROUP_BY_OR_ORDER_BY Accuracy']:.4f}"
        ]
    }
    metrics_df = pd.DataFrame(metrics)
    complexity_df = pd.DataFrame(complexity_summary)

    metrics_df.to_csv('results_metrics.csv', index=False)
    complexity_df.to_csv('results_complexity_breakdown.csv', index=False)

    print("--- Evaluation Complete ---")
    print(f"Items evaluated: {total_count}")
    print(f"Exact Match Accuracy: {overall['Exact Match Accuracy']:.4f}")
    print(f"Execution Accuracy: {overall['Execution Accuracy']:.4f}")
    print(f"Parsing Success Rate: {overall['Parsing Success Rate']:.4f}")
    print(f"Average BLEU: {overall['Average BLEU']:.4f}")
    print(f"SELECT Clause Accuracy: {overall['SELECT Clause Accuracy']:.4f}")
    print(f"FROM Clause Accuracy: {overall['FROM Clause Accuracy']:.4f}")
    print(f"WHERE Clause Accuracy (on items with WHERE): {overall['WHERE Clause Accuracy']:.4f} ({where_correct}/{where_total})")
    print(f"JOIN Accuracy (on items with JOIN): {overall['JOIN Accuracy']:.4f} ({join_correct}/{join_total})")
    print(f"GROUP BY / ORDER BY Accuracy (on items with GROUP/ORDER): {overall['GROUP_BY_OR_ORDER_BY Accuracy']:.4f} ({group_correct}/{group_total})")
    print("\nSaved detailed per-item results to 'agent1_individual_query_results.csv'")
    print("Saved aggregated metrics to 'agent1_aggregated_results.csv'")
    print("Saved complexity breakdown to 'agent1_complexity_breakdown.csv'")

if __name__ == "__main__":
    main()
