"""Gap. Обучение и ранжирование объявлений для отдельной поисковой выдачи."""
import argparse
import base64
import gc
import os
import re
import subprocess
import sys
import zlib
from functools import lru_cache
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

SEED = 42
THREADS = max(1, (os.cpu_count() or 2) - 1)
KEYS = ["search_id", "item_id"]
INPUTS = ("train.csv.gz", "test.csv.gz", "sample_submission.csv", "pack_submission.py")


def find_data(data=None):
    """Проверяем только известные каталоги. Идентификаторы читаем как строки."""
    paths = [Path(data)] if data else [Path("data"), Path("."), Path("../Research/data")]
    for path in paths:
        if all((path / name).is_file() for name in INPUTS):
            return path.resolve()
    raise FileNotFoundError("Укажите папку с файлами задания: " + ", ".join(INPUTS))


# %% Базовые и относительные признаки
categorical = ["category", "location_id"]
numeric = [
    "pctr", "price", "item_age_days",
    "user_known", "user_history_present", "user_views_7d",
    "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
features = numeric + categorical
assert len(features) == len(set(features))
assert not set(features) & {"search_id", "item_id", "target", "day", "query", "title"}


relative = ["pctr_rank", "price_rank", "age_rank", "pctr_gap", "pctr_z",
            "log_price_ratio", "log_age_ratio", "group_size"]

def relative_features(x):
    """Сравниваем строку только с кандидатами той же выдачи."""
    group = x.groupby("search_id", sort=False)
    out = pd.DataFrame(index=x.index)
    n = group.pctr.transform("size")
    for col, name, ascending in [("pctr", "pctr_rank", False),
                                  ("price", "price_rank", True),
                                  ("item_age_days", "age_rank", True)]:
        rank = group[col].rank(method="average", ascending=ascending)
        out[name] = rank / n
    out["pctr_gap"] = group.pctr.transform("max") - x.pctr
    sigma = group.pctr.transform("std")
    out["pctr_z"] = ((x.pctr - group.pctr.transform("mean")) /
                     sigma.where(sigma > 1e-12)).fillna(0)
    for col, name in [("price", "log_price_ratio"), ("item_age_days", "log_age_ratio")]:
        med = group[col].transform("median")
        out[name] = np.log1p(x[col].astype(float)) - np.log1p(med.astype(float))
    out["group_size"] = n
    return out[relative].astype("float32")


# %% Текст запроса и заголовка
text_columns = ["query_tokens", "title_tokens", "title_chars", "query_coverage",
                "title_coverage", "jaccard", "phrase_match", "digit_coverage",
                "trigram_coverage", "text_missing"]

def normalize(value):
    clean = value.lower().replace("ё", "е").replace("[скрыто]", " ")
    return re.findall(r"[а-яa-z0-9]+", clean)

def trigrams(line):
    return {line[i:i+3] for i in range(len(line)-2)}

@lru_cache(maxsize=2048)
def parse_query(query):
    words = normalize(query)
    line = " ".join(words)
    return words, set(words), line, set(re.findall(r"\d+", line)), trigrams(line)

def text_features(query, title):
    words, q, phrase, numbers, grams = parse_query(query)
    tokens = normalize(title)
    t = set(tokens)
    line = " ".join(tokens)
    lengths = (len(words), len(tokens), len(line))
    if not q or not t:
        return lengths + (np.nan,)*6 + (1,)
    common = len(q & t)
    title_numbers = set(re.findall(r"\d+", line))
    digits = len(numbers & title_numbers)/len(numbers) if numbers else np.nan
    partial = len(grams & trigrams(line))/len(grams) if grams else np.nan
    exact = int((" " + phrase + " ") in (" " + line + " "))
    return lengths + (common/len(q), common/len(t), common/len(q | t),
                      exact, digits, partial, 0)


# %% Взаимодействия и история
def interactions(x, groups):
    z = pd.DataFrame(index=x.index)
    p = x.pctr
    match = x.trigram_coverage
    z["pctr_text"] = p*match
    z["pctr_number"] = p*x.digit_coverage
    z["pctr_fresh"] = p*(1-x.age_rank)
    z["pctr_cheap"] = p*(1-x.price_rank)
    z["text_price"] = match*x.log_price_ratio
    z["text_rank_gap"] = x.pctr_rank - match.groupby(groups, sort=False).rank(
        pct=True, method="average", ascending=False)
    z["pctr_per_day_log"] = p/(1+np.log1p(x.item_age_days))
    z["price_distance"] = x.log_price_ratio.abs()
    z["typical_price_pctr"] = p/(1+z.price_distance)
    z["text_above_median"] = match - match.groupby(groups, sort=False).transform("median")
    return z.astype("float32")


def history_features(x, groups):
    z = pd.DataFrame(index=x.index)
    viewed = x.user_item_views_7d
    total = x.user_views_7d
    cat = x.user_logcat_views_7d
    distance = x.price_vs_user_logcat_median_7d.abs()
    z["prior_item"] = (viewed > 0).astype(float)
    z["item_fraction"] = viewed/(1+total)
    z["item_in_category"] = viewed/(1+cat)
    z["recent_item"] = np.log1p(viewed)*np.exp2(-x.user_item_hours_since_view/24)
    z["recent_category"] = x.user_logcat_view_share_7d*np.exp2(-x.user_logcat_hours_since_view/24)
    z["budget_distance"] = distance
    z["budget_rank"] = distance.groupby(groups, sort=False).rank(method="average", pct=True)
    z["budget_pctr"] = x.pctr/(1+distance)
    z["budget_support"] = np.log1p(cat)/(1+distance)
    z["recent_budget"] = z.recent_category/(1+distance)
    return z.astype("float32")


# %% Латентная семантика
def clean_text(s):
    return s.lower().replace("ё", "е").replace("[скрыто]", " ")

def fit_lsa(filename, days):
    # Собираем один документ на выдачу, даже если она пересекла границу блока.
    docs = {}
    fields = ["search_id", "day", "query", "title"]
    for block in pd.read_csv(filename, usecols=fields, chunksize=60000, keep_default_na=False,
                             dtype={"search_id":str}):
        rows = block.loc[block.day.isin(days)]
        for sid, part in rows.groupby("search_id", sort=False):
            if sid not in docs:
                docs[sid] = part["query"].iat[0]
            docs[sid] += " " + " ".join(part["title"])
    tfidf = TfidfVectorizer(preprocessor=clean_text, token_pattern=r"(?u)\b[а-яa-z0-9]{2,}\b",
                            min_df=4, max_features=40000, sublinear_tf=True, dtype=np.float32)
    matrix = tfidf.fit_transform(docs.values())
    svd = TruncatedSVD(n_components=96, n_iter=5, random_state=SEED)
    with threadpool_limits(limits=1):
        svd.fit(matrix)
    print("Документы × слова", matrix.shape, "· компонент", svd.n_components)
    print(f"Доля объяснённой дисперсии {svd.explained_variance_ratio_.sum():.2%}")
    return tfidf, svd, set(docs)


def semantic_batch(query, title, vectorizer, projection):
    # Запрос повторяется, поэтому преобразуем его только один раз на блок.
    codes, texts = pd.factorize(query, sort=False)
    q = projection.transform(vectorizer.transform(texts))[codes]
    t = projection.transform(vectorizer.transform(title))
    q_norm = np.linalg.norm(q, axis=1)
    t_norm = np.linalg.norm(t, axis=1)
    denom = q_norm*t_norm
    cos = np.divide(np.einsum("ij, ij->i", q, t), denom,
                    out=np.full(len(q), np.nan, dtype="float32"), where=denom>1e-10)
    return np.column_stack([np.clip(cos,-1, 1), q_norm, t_norm]).astype("float32")


# %% Матрицы признаков
def informative_ids(train_path):
    """Отбираем целые группы, у которых есть сравнения между разными уровнями target."""
    parts = []
    for part in pd.read_csv(train_path, usecols=["search_id", "target", "day"],
                            dtype={"search_id":str, "target":"int8", "day":"int8"}, chunksize=100_000):
        parts.append(part.groupby("search_id", sort=False).agg(
            lo=("target", "min"), hi=("target", "max"), d0=("day", "min"), d1=("day", "max")))
    stats = pd.concat(parts).groupby(level=0, sort=False).agg({"lo":"min", "hi":"max", "d0":"min", "d1":"max"})
    assert stats.d0.eq(stats.d1).all() and set(stats.d0)==set(range(5))
    return set(stats.index[stats.lo < stats.hi]), set(stats.index)


def make_matrix(filename, lsa, eligible=None):
    """Обучение и тест используют одинаковые преобразования. В тесте сохраняем все строки."""
    fitting = eligible is not None
    dtype = {x:"float32" for x in numeric}
    dtype.update({"category":"int32", "location_id":"int32", "pctr":"float64",
                  "search_id":str, "item_id":str, "day":"int8", "query":str, "title":str})
    if fitting:
        dtype["target"]="int8"
    chunks = []
    # Строки идентификаторов читаем как текст, пропуски числовых полей остаются NaN.
    for block in pd.read_csv(filename, usecols=list(dtype), dtype=dtype, chunksize=30_000,
                             keep_default_na=False, na_values={k:[""] for k in numeric}):
        if fitting:
            block = block.loc[block.search_id.isin(eligible)]
        if block.empty:
            continue
        block = block.reset_index(drop=True)
        assert block.search_id.ne("").all() and block.item_id.ne("").all()
        words = [text_features(q, t) for q, t in zip(block["query"], block.title)]
        block[text_columns] = np.asarray(words, dtype="float32")
        block[["lsa_cos", "lsa_query_norm", "lsa_title_norm"]] = semantic_batch(
            block["query"], block.title, *lsa)
        block = block.drop(columns=["query", "title"])
        if fitting:
            block = block.drop(columns="item_id")
        chunks.append(block)
    frame = pd.concat(chunks, ignore_index=True)
    del chunks
    if fitting:
        frame = frame.sort_values("search_id", kind="stable", ignore_index=True)
        assert set(frame.search_id)==eligible
    else:
        assert not frame.duplicated(KEYS).any() and frame.day.min()>4
    ids = frame.search_id
    groups = pd.factorize(ids, sort=False)[0].astype("int32")
    frame[relative] = relative_features(frame[["search_id", "pctr", "price", "item_age_days"]])
    base = frame[features+relative+text_columns]

    semantic = frame[["lsa_cos", "lsa_query_norm", "lsa_title_norm"]].copy()
    grouped = semantic.lsa_cos.groupby(groups, sort=False)
    semantic["lsa_rank"] = grouped.rank(ascending=False, method="average", pct=True)
    semantic["lsa_gap"] = grouped.transform("max") - semantic.lsa_cos
    X = pd.concat([base, interactions(base, groups), history_features(base, groups),
                   semantic.astype("float32")], axis=1)
    assert X.shape[1] == 58
    assert X.columns.is_unique and not set(X)&{"day", "search_id", "item_id", "target"}
    assert not any(np.isinf(X[col].to_numpy()).any() for col in X)
    print(filename.name, X.shape, "выдач", int(groups.max())+1, "дни", sorted(frame.day.unique().tolist()))
    if fitting:
        assert (np.diff(groups)>=0).all() and set(frame.target)=={0, 1, 3}
        return X, frame.target.to_numpy(copy=True), groups
    return X, frame[KEYS].copy()


def prepare(data):
    """Единый порядок столбцов и соответствие строк теста шаблону."""
    src = data/"train.csv.gz"
    useful, train_ids = informative_ids(src)
    # Оставляем словарь на днях 0–2, как при подборе моделей.
    vectorizer, projection, corpus = fit_lsa(src, (0, 1, 2))
    assert corpus.issubset(train_ids)
    lsa = (vectorizer, projection)
    with threadpool_limits(limits=1):
        train, labels, groups = make_matrix(src, lsa, useful)
        test, keys = make_matrix(data/"test.csv.gz", lsa)
    assert train_ids.isdisjoint(keys.search_id)
    assert list(train)==list(test)
    sample = pd.read_csv(data/"sample_submission.csv", dtype={k:str for k in KEYS}, keep_default_na=False)
    assert list(sample)==KEYS+["score"] and not sample.duplicated(KEYS).any()
    assert len(sample)==len(keys)
    # Индекс каждой строки шаблона в исходном порядке теста.
    ix = pd.MultiIndex.from_frame(keys).get_indexer(pd.MultiIndex.from_frame(sample[KEYS]))
    assert (ix>=0).all() and len(np.unique(ix))==len(ix)
    print("Ключи теста совпали с шаблоном", len(ix))
    return train, labels, groups, test, ix


# %% Обучение
# steps задаёт длину отдельных этапов обучения, trees — срез при прогнозе.
PLANS = {
    "A": dict(depth=6, lr=0.08, l2=5, share=0.80, neighbors=3, steps=(240, 80), trees=290, weight=7),
    "B": dict(depth=5, lr=0.10, l2=8, share=0.90, neighbors=2, steps=(240,), trees=230, weight=36),
    "C": dict(depth=7, lr=0.07, l2=10, share=0.80, neighbors=4, steps=(240, 120), trees=330, weight=57),
}


def train_ranker(pool, plan, threads):
    """Продолжаем A и C с их собственных первых 240 деревьев."""
    loss = ("YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;"
            f"permutations=2;num_neighbors={plan['neighbors']}")
    model = None
    for steps in plan["steps"]:
        next_model = cb.CatBoostRanker(
            loss_function=loss, eval_metric="NDCG:top=10;type=Base;denominator=LogPosition",
            iterations=steps, depth=plan["depth"], learning_rate=plan["lr"],
            l2_leaf_reg=plan["l2"], bootstrap_type="Bernoulli", subsample=plan["share"],
            border_count=64, one_hot_max_size=50, max_ctr_complexity=1,
            task_type="CPU", random_seed=SEED, thread_count=threads,
            allow_writing_files=False, verbose=60,
        )
        next_model.fit(pool, init_model=model)
        model = next_model
    assert model.tree_count_ == sum(plan["steps"])
    return model


def predict_components(train, labels, groups, test, order, threads=THREADS):
    """Возвращает три столбца прогнозов в порядке строк исходного шаблона."""
    pool = cb.Pool(train, label=labels, group_id=groups,
                   cat_features=categorical, thread_count=threads)
    scores = {}
    for name, plan in PLANS.items():
        print(f"Модель {name} · этапы {plan['steps']} · срез {plan['trees']}", flush=True)
        model = train_ranker(pool, plan, threads)
        assert model.feature_names_ == list(test)
        raw = model.predict(test, ntree_end=plan["trees"], thread_count=threads)
        scores[name] = raw[order]
        assert np.isfinite(scores[name]).all()
    return scores


# %% Ансамбль
def rank_blend(scores, search_ids):
    """Суммируем места внутри каждой выдачи. Минимальное место получает больший скор."""
    result = np.zeros(len(search_ids), dtype=np.float64)
    for name, plan in PLANS.items():
        raw = pd.Series(np.asarray(scores[name]))
        if len(raw) != len(result) or not np.isfinite(raw).all():
            raise ValueError(f"Некорректный прогноз модели {name}")
        ranks = raw.groupby(np.asarray(search_ids), sort=False).rank(
            ascending=False, method="average"
        )
        result += plan["weight"] * (-2 * ranks.to_numpy())
    return result


def build_submission(data, scores):
    sample = pd.read_csv(data / "sample_submission.csv", dtype={k: str for k in KEYS},
                         keep_default_na=False)
    sample["score"] = rank_blend(scores, sample.search_id)
    assert list(sample) == [*KEYS, "score"] and not sample.duplicated(KEYS).any()
    assert np.isfinite(sample.score).all()
    return sample


# %% Экспорт
def verify_top10(sample, packed):
    """Независимо сортируем кандидатов и сверяем все позиции с бинарным содержимым ответа."""
    header, fingerprint, payload = packed.read_text("ascii").splitlines()
    assert header == "BOOTCAMP-TOP10-1" and len(fingerprint) == 64
    group = pd.factorize(sample.search_id, sort=True)[0]
    item = pd.factorize(sample.item_id, sort=True)[0]
    sizes = np.bincount(group)
    offsets = np.repeat(np.cumsum(sizes) - sizes, sizes)
    position = np.arange(len(group)) - offsets
    local_item = np.empty_like(group)
    local_item[np.lexsort((item, group))] = position
    order = np.lexsort((item, -sample.score.to_numpy(), group))
    expected = local_item[order[position < 10]]
    dtype = "u1" if sizes.max() <= 256 else "<u2" if sizes.max() <= 65536 else "<u4"
    actual = np.frombuffer(zlib.decompress(base64.b64decode(payload, validate=True)), dtype=dtype)
    np.testing.assert_array_equal(actual, expected)
    print(f"Проверено выдач: {len(sizes):,}. Позиций: {len(actual):,}.")


def export(data, output, submission):
    output.mkdir(parents=True, exist_ok=True)
    csv = output / "submission.csv"
    packed = output / "submission-top10.txt"
    submission.to_csv(csv, index=False, mode="x")
    subprocess.run([sys.executable, str(data / "pack_submission.py"), str(csv),
                    "--candidates", str(data / "test.csv.gz"), "--output", str(packed)], check=True)
    verify_top10(submission, packed)
    print("Файлы готовы:", csv, packed)


def check_output(output):
    for name in ("submission.csv", "submission-top10.txt"):
        if (output / name).exists():
            raise FileExistsError(f"{output / name} уже существует. Выберите другую папку результата.")


# %% Командная строка
def main():
    parser = argparse.ArgumentParser(description="Gap · обучение и прогноз NDCG@10")
    parser.add_argument("--data", type=Path, help="Каталог с четырьмя файлами задания")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")
    data = find_data(args.data)
    check_output(args.output)
    matrices = prepare(data)
    scores = predict_components(*matrices, threads=args.threads)
    del matrices
    gc.collect()
    export(data, args.output, build_submission(data, scores))


if __name__ == "__main__":
    main()
