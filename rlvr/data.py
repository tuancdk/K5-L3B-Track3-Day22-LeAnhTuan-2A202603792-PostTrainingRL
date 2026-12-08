"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_SPACE = " \t\n\r\f\v"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _tokenize(expr: str) -> list[tuple[str, object]]:
    """Tách expr thành token ("num", int) hoặc ("op", ký tự)."""
    tokens: list[tuple[str, object]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _SPACE:
            i += 1
            continue
        if ch in _DIGITS:
            j = i
            while j < n and expr[j] in _DIGITS:
                j += 1
            tokens.append(("num", int(expr[i:j])))
            i = j
            continue
        if ch in "+-*()":
            tokens.append(("op", ch))
            i += 1
            continue
        raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


def _parse(expr: str):
    """Parse thành cây: int (lá) hoặc (op, trái, phải). Dấu âm chỉ được liền trước literal."""
    tokens = _tokenize(expr)
    # Vị trí ký tự của mỗi token để kiểm dấu âm liền trước literal.
    positions = []
    i = 0
    for kind, value in tokens:
        while expr[i] in _SPACE:
            i += 1
        positions.append(i)
        i += len(str(value)) if kind == "num" else 1
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def primary():
        nonlocal pos
        tok = peek()
        if tok is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        if tok == ("op", "("):
            pos += 1
            node = additive()
            if peek() != ("op", ")"):
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return node
        if tok == ("op", "-"):
            nxt = tokens[pos + 1] if pos + 1 < len(tokens) else None
            if nxt is None or nxt[0] != "num" or positions[pos + 1] != positions[pos] + 1:
                raise ValueError("Dấu âm phải đứng liền trước literal số nguyên.")
            pos += 2
            return -nxt[1]
        if tok[0] == "num":
            pos += 1
            return tok[1]
        raise ValueError(f"Token không mong đợi: {tok[1]!r}")

    def multiplicative():
        nonlocal pos
        node = primary()
        while peek() == ("op", "*"):
            pos += 1
            node = ("*", node, primary())
        return node

    def additive():
        nonlocal pos
        node = multiplicative()
        while peek() in (("op", "+"), ("op", "-")):
            op = tokens[pos][1]
            pos += 1
            node = (op, node, multiplicative())
        return node

    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    tree = additive()
    if pos != len(tokens):
        raise ValueError("Thừa token sau biểu thức.")
    return tree


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(int(node))
    op, left, right = node
    left, right = _canonical(left), _canonical(right)
    if op in "+*" and right < left:
        left, right = right, left
    return f"({left}{op}{right})"


def _check_int(value, name: str, lo: int | None = None, hi: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} phải là int (không nhận bool).")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ValueError(f"{name} ngoài miền: {value}")
    return value


def _check_passrates(passrates) -> dict[str, dict]:
    """Kiểm từng dòng passrate, trả dict id -> dòng. Sai hoặc trùng ID gây ValueError."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        rid, family = row.get("id"), row.get("family")
        if not isinstance(rid, str) or not rid:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError(f"family sai ở {rid}.")
        _check_int(row.get("c"), f"c của {rid}", 0, 8)
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError(f"n của {rid} phải bằng 8.")
        if rid in by_id:
            raise ValueError(f"ID trùng: {rid}")
        by_id[rid] = row
    return by_id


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
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_parse(expr))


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
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if isinstance(heldout_families, str) or not all(isinstance(f, str) for f in heldout_families):
        raise ValueError("heldout_families phải là tập tên họ (str).")
    heldout = set(heldout_families)
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        rid, family, expr = row.get("id"), row.get("family"), row.get("expr")
        prompt, split = row.get("prompt"), row.get("split")
        if not isinstance(rid, str) or not rid:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError(f"family sai ở {rid}.")
        if not isinstance(expr, str):
            raise ValueError(f"expr sai ở {rid}.")
        if not isinstance(prompt, list) or not prompt or not all(
                isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
                for m in prompt):
            raise ValueError(f"prompt sai ở {rid}.")
        if split not in _SPLITS:
            raise ValueError(f"split sai ở {rid}: {split!r}")
        if family in heldout:
            target = "heldout"
        elif split in ("train_pool", "dev"):
            target = split
        else:
            raise ValueError(f"Họ {family} không thuộc held-out nhưng có split {split}.")
        fingerprint = expr_fingerprint(expr)
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((rid, _SPLIT_PRIORITY[target], canonical), target, fingerprint, row))
    prepared.sort(key=lambda item: item[0])

    out: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    for (rid, _, _), target, fingerprint, row in prepared:
        phash = prompt_hash(row["prompt"])
        if rid in seen_ids or phash in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(rid)
        seen_prompts.add(phash)
        seen_prints.add(fingerprint)
        out[target].append(copy.deepcopy(row))
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    _check_int(G, "G", 1)
    p = float(p)
    if p in (0.0, 1.0) or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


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
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    _check_int(n, "n", 0)
    _check_int(lo, "lo", 0, 8)
    _check_int(hi, "hi", 0, 8)
    if lo > hi:
        raise ValueError("Cần lo <= hi.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    by_id = _check_passrates(passrates)
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    families = sorted(queues)
    cursor = {family: 0 for family in families}
    selected: list[str] = []
    while len(selected) < n:
        for family in families:
            if cursor[family] < len(queues[family]):
                selected.append(queues[family][cursor[family]])
                cursor[family] += 1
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
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _check_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có phần tử lặp.")
    _check_int(G, "G", 1)
    if not ids:
        return 0.0
    probs = []
    for rid in ids:
        if rid not in by_id:
            raise ValueError(f"Thiếu ID: {rid}")
        probs.append(zero_std_prob(by_id[rid]["c"] / 8, G))
    return sum(probs) / len(probs)
