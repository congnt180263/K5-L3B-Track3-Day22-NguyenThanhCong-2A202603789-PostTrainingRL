"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int_not_bool(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi str.")

    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in "+*()-":
            if ch == "-" and (not tokens or tokens[-1][0] in {"OP", "LPAREN"}):
                # Dấu âm liền trước literal số nguyên thập phân ASCII
                j = i + 1
                if j >= n or not ("0" <= expr[j] <= "9"):
                    raise ValueError(f"Cú pháp dấu âm không hợp lệ tại vị trí {i}.")
                while j < n and "0" <= expr[j] <= "9":
                    j += 1
                tokens.append(("NUM", str(int(expr[i:j]))))
                i = j
            else:
                tok_type = "LPAREN" if ch == "(" else "RPAREN" if ch == ")" else "OP"
                tokens.append((tok_type, ch))
                i += 1
            continue
        if "0" <= ch <= "9":
            j = i
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("NUM", str(int(expr[i:j]))))
            i = j
            continue
        raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")

    if not tokens:
        raise ValueError("Biểu thức rỗng.")

    pos = 0

    def parse_add_sub() -> str:
        nonlocal pos
        left = parse_mul()
        while pos < len(tokens) and tokens[pos][0] == "OP" and tokens[pos][1] in {"+", "-"}:
            op = tokens[pos][1]
            pos += 1
            right = parse_mul()
            if op == "+":
                a, b = sorted((left, right))
                left = f"({a}+{b})"
            else:
                left = f"({left}-{right})"
        return left

    def parse_mul() -> str:
        nonlocal pos
        left = parse_atom()
        while pos < len(tokens) and tokens[pos][0] == "OP" and tokens[pos][1] == "*":
            pos += 1
            right = parse_atom()
            a, b = sorted((left, right))
            left = f"({a}*{b})"
        return left

    def parse_atom() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Thiếu toán hạng ở cuối biểu thức.")
        tok_type, tok_val = tokens[pos]
        if tok_type == "NUM":
            pos += 1
            return tok_val
        if tok_type == "LPAREN":
            pos += 1
            inner = parse_add_sub()
            if pos >= len(tokens) or tokens[pos][0] != "RPAREN":
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return inner
        raise ValueError(f"Token không mong đợi: {tok_val!r}")

    result = parse_add_sub()
    if pos != len(tokens):
        raise ValueError("Cú pháp biểu thức dư token ở cuối.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or not all(
        _is_nonempty_str(fam) for fam in heldout_families
    ):
        raise ValueError("heldout_families phải chứa các chuỗi khác rỗng.")
    heldout_set = set(heldout_families)

    prepared: list[tuple[tuple[str, int, int, str], dict, str, str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là chuỗi khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt phải là danh sách message dict khác rỗng.")
        if split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ: {split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if split == "heldout":
                raise ValueError(f"Họ {family!r} không thuộc heldout_families nhưng có split='heldout'.")
            target_split = split

        fp = expr_fingerprint(expr)
        phash = prompt_hash(prompt)
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        sort_key = (row_id, _SPLIT_PRIORITY[target_split], _SPLIT_PRIORITY[split], canonical)
        prepared.append((sort_key, row, target_split, phash, fp))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, phash, fp in prepared:
        row_id = row["id"]
        if row_id in seen_ids or phash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(phash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or p < 0.0 or p > 1.0:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int_not_bool(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if p == 0.0 or p == 1.0 or G == 1:
        return 1.0
    p_f = float(p)
    return float((p_f ** G) + ((1.0 - p_f) ** G))


def _validate_passrate_rows(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list các dict.")
    by_id: dict[str, tuple[str, int]] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong passrates phải là dict.")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là chuỗi khác rỗng.")
        if row_id in by_id:
            raise ValueError(f"Trùng id trong passrates: {row_id!r}")
        if not _is_int_not_bool(c) or not (0 <= c <= 8):
            raise ValueError(f"c phải là int trong [0, 8], nhận {c!r}.")
        if "n" in row:
            total_n = row["n"]
            if not _is_int_not_bool(total_n) or total_n != 8:
                raise ValueError(f"Trường n nếu có phải bằng 8, nhận {total_n!r}.")
        by_id[row_id] = (family, c)
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int_not_bool(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int_not_bool(lo) or not _is_int_not_bool(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    by_id = _validate_passrate_rows(passrates)
    eligible = [
        (abs(c - 4), row_id, family)
        for row_id, (family, c) in by_id.items()
        if lo <= c <= hi
    ]
    eligible.sort(key=lambda item: (item[0], item[1]))

    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []
    if not per_family:
        return [item[1] for item in eligible[:n]]

    buckets: dict[str, list[str]] = {}
    for _, row_id, family in eligible:
        buckets.setdefault(family, []).append(row_id)

    family_names = sorted(buckets)
    indices = {fam: 0 for fam in family_names}
    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            idx = indices[fam]
            if idx < len(buckets[fam]):
                selected.append(buckets[fam][idx])
                indices[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int_not_bool(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list các str.")

    by_id = _validate_passrate_rows(passrates)
    seen_req: set[str] = set()
    probs: list[float] = []
    for req_id in ids:
        if not _is_nonempty_str(req_id):
            raise ValueError("Mỗi ID trong ids phải là str khác rỗng.")
        if req_id in seen_req:
            raise ValueError(f"Trùng ID trong ids: {req_id!r}")
        if req_id not in by_id:
            raise ValueError(f"Thiếu ID trong passrates: {req_id!r}")
        seen_req.add(req_id)
        _, c = by_id[req_id]
        probs.append(zero_std_prob(c / 8.0, G))

    if not probs:
        return 0.0
    return sum(probs) / len(probs)
