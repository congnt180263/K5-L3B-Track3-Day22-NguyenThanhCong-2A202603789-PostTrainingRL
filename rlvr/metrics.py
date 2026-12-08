"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int_not_bool(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int_not_bool(n) and _is_int_not_bool(c) and _is_int_not_bool(k)):
        raise ValueError("n, c, k phải là int.")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải khác rỗng và có cùng tập ID.")
    if not _is_int_not_bool(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int_not_bool(seed):
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[float]] = {}
    all_deltas: list[float] = []
    for row_id in sorted(a):
        if not _is_nonempty_str(row_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        val_a = a[row_id]
        val_b = b[row_id]
        fam = families[row_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ phải là str khác rỗng.")
        delta = float(val_a) - float(val_b)
        all_deltas.append(delta)
        by_family.setdefault(fam, []).append(delta)

    family_deltas = [by_family[fam] for fam in sorted(by_family)]
    total_ids = len(all_deltas)
    point_est = sum(all_deltas) / total_ids

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_ids)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_metrics(group_rows: list[dict], k_vals: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    greedy_corrects: list[int] = []
    formatted_sum = 0
    truncated_sum = 0
    length_sum = 0

    for row in group_rows:
        by_id.setdefault(row["id"], []).append(row)
        if row["greedy"]:
            greedy_corrects.append(row["correct"])
        formatted_sum += int(row["formatted"])
        truncated_sum += int(row["truncated"])
        length_sum += row["length"]

    result: dict[str, float] = {}
    num_ids = len(by_id)
    for k in k_vals:
        total_pass = 0.0
        for id_rows in by_id.values():
            sampled = [r for r in id_rows if not r["greedy"]]
            n = len(sampled)
            c = sum(r["correct"] for r in sampled)
            total_pass += pass_at_k(n, c, k)
        result[f"pass_at_{k}"] = float(total_pass / num_ids)

    total_rows = len(group_rows)
    result["greedy_accuracy"] = float(sum(greedy_corrects) / len(greedy_corrects))
    result["format_rate"] = float(formatted_sum / total_rows)
    result["truncation_rate"] = float(truncated_sum / total_rows)
    result["mean_length"] = float(length_sum / total_rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(k_list, (tuple, list)) or not k_list:
        raise ValueError("k_list phải là dãy int dương không rỗng.")
    k_vals: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int_not_bool(k) or k <= 0 or k in seen_k:
            raise ValueError("k_list phải chứa các int dương duy nhất.")
        seen_k.add(k)
        k_vals.append(k)

    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_families: dict[tuple[str, str], str] = {}
    pair_indices: dict[tuple[str, str], set[int]] = {}
    pair_counts: dict[tuple[str, str], list[int]] = {}  # [non_greedy_count, greedy_count]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(row_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_int_not_bool(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_int_not_bool(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int_not_bool(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, row_id)
        if pair in pair_families:
            if pair_families[pair] != fam:
                raise ValueError(f"Cặp {pair} có nhiều hơn một họ.")
        else:
            pair_families[pair] = fam
            pair_indices[pair] = set()
            pair_counts[pair] = [0, 0]

        if sample_idx in pair_indices[pair]:
            raise ValueError(f"Trùng sample_idx {sample_idx} trong cặp {pair}.")
        pair_indices[pair].add(sample_idx)
        pair_counts[pair][1 if greedy else 0] += 1

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(k_vals)
    for pair, (non_greedy_cnt, greedy_cnt) in pair_counts.items():
        if non_greedy_cnt < 1 or greedy_cnt != 1:
            raise ValueError(f"Cặp {pair} phải có >= 1 mẫu thường và đúng 1 mẫu greedy.")
        if max_k > non_greedy_cnt:
            raise ValueError(f"k={max_k} vượt quá số mẫu thường ({non_greedy_cnt}) của cặp {pair}.")

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_metrics = _compute_metrics(ckpt_rows, k_vals)
        by_fam_rows: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            by_fam_rows.setdefault(row["family"], []).append(row)
        ckpt_metrics["by_family"] = {
            fam: _compute_metrics(by_fam_rows[fam], k_vals)
            for fam in sorted(by_fam_rows)
        }
        summary[ckpt] = ckpt_metrics

    return summary
