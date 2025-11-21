import sqlparse
from sqlparse.sql import IdentifierList, Identifier, Parenthesis, Token
from sqlparse.tokens import Keyword, DML, Whitespace, Punctuation, Name
from typing import List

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
print(extract_tables_from_sql("SELECT COUNT(DISTINCT singer_id) FROM singer;"))
# -> ['singer']

print(extract_tables_from_sql("SELECT * FROM `schema`.`singer` AS s JOIN album a ON a.singer_id = s.singer_id"))
# -> ['singer', 'album']

print(extract_tables_from_sql("WITH cte AS (SELECT * FROM songs) SELECT * FROM cte JOIN artists ON artists.id = cte.artist_id"))
# -> ['cte', 'artists']  