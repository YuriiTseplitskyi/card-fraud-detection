"""Does the name on the card fit the e-mail address of the account?

`ehs_`, `holder_`, `hcc_` and `heap_` columns. Uses only the user's own rows.
"""

import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from card_fraud.tables import ratio

LETTERS = re.compile(r"[a-z]+")
PLACEHOLDER = re.compile(r"\b(?:test|unknown|none|null|sample|demo|holder|cardholder|name|user)\b")


def letters(text: str) -> str:
    return "".join(LETTERS.findall(text.lower()))


def similarity(left: str, right: str) -> float:
    """0 for no common letters, 1 for equal strings."""
    if not left or not right:
        return 0.0
    return 1.0 if left == right else SequenceMatcher(None, left, right).ratio()


def holder_pairs(users: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """One row per user and holder name, compared with the letters of the e-mail handle."""
    raw = tx["card_holder"].str.strip().str.lower()
    rows = pd.DataFrame(
        {
            "id_user": tx["id_user"],
            "holder": raw.map(lambda text: " ".join(LETTERS.findall(text))),
            "digit": raw.str.contains(r"\d"),
            "symbol": raw.str.contains(r"[^a-z\s]"),
            "placeholder": raw.str.contains(PLACEHOLDER),
            "card": tx["card_mask_hash"],
        }
    )
    pairs = (
        rows.groupby(["id_user", "holder"])
        .agg(
            tx_count=("holder", "size"),
            card_count=("card", "nunique"),
            digit=("digit", "mean"),
            symbol=("symbol", "mean"),
            placeholder=("placeholder", "mean"),
        )
        .reset_index()
    )
    handle = users["email"].where(users["email"].str.contains("@", regex=False), "")
    handles = handle.str.split("@", n=1).str[0].map(letters)
    pairs["handle"] = pairs["id_user"].map(dict(zip(users["id_user"], handles, strict=True)))
    pairs["share"] = pairs["tx_count"] / pairs.groupby("id_user")["tx_count"].transform("sum")

    tokens = pairs["holder"].str.split()
    pairs["tokens"] = tokens
    pairs["full"] = tokens.map("".join)
    pairs["reversed"] = tokens.map(lambda words: "".join(words[::-1]))
    pairs["first"] = tokens.map(lambda words: words[0] if words else "")
    pairs["last"] = tokens.map(lambda words: words[-1] if words else "")
    # SequenceMatcher depends on the order of its arguments, and the features use both orders
    for name in ["full", "reversed", "first", "last"]:
        both = list(zip(pairs[name], pairs["handle"], strict=True))
        pairs[f"sim_{name}"] = [similarity(holder, handle) for holder, handle in both]
        pairs[f"handle_sim_{name}"] = [similarity(handle, holder) for holder, handle in both]
    pairs["best_similarity"] = pairs.filter(like="handle_sim_").max(axis=1)
    # The most used name comes first
    return pairs.sort_values(
        ["id_user", "tx_count", "holder"], ascending=[True, False, True], kind="mergesort"
    ).reset_index(drop=True)


def holder_content_features(
    users: pd.DataFrame, tx: pd.DataFrame, pairs: pd.DataFrame
) -> pd.DataFrame:
    """How odd the holder names look and how well they match the e-mail handle."""
    by_user = pairs.groupby("id_user")
    out = pd.DataFrame(index=by_user.size().index)
    out["holder_unique_count"] = by_user.size()
    out["holder_entropy"] = (
        (-pairs["share"] * np.log(pairs["share"])).groupby(pairs["id_user"]).sum()
    )
    out["holder_top1_count"] = by_user["tx_count"].max()
    out["holder_top1_share"] = by_user["share"].max()
    out["holder_top3_count"] = pairs[by_user.cumcount() < 3].groupby("id_user")["tx_count"].sum()
    out["holder_top3_share"] = out["holder_top3_count"] / by_user["tx_count"].sum()
    for name in ["placeholder", "digit", "symbol"]:
        out[f"holder_{name}_rate"] = by_user[name].mean()
    for name, size in {
        "token_count": pairs["tokens"].str.len(),
        "alpha_len": pairs["full"].str.len(),
    }.items():
        out[f"holder_{name}_mean"] = size.groupby(pairs["id_user"]).mean()
        out[f"holder_{name}_max"] = size.groupby(pairs["id_user"]).max()

    exact = (pairs["full"] == pairs["handle"]) | (pairs["reversed"] == pairs["handle"])
    contains = [
        bool(holder and email and (holder in email or email in holder))
        for holder, email in zip(pairs["full"], pairs["handle"], strict=True)
    ]
    match = pd.DataFrame(
        {
            "similarity": pairs["sim_full"],
            "reverse_similarity": pairs["sim_reversed"],
            "first_similarity": pairs["sim_first"],
            "last_similarity": pairs["sim_last"],
            "exact_match": exact.astype(float),
            "contains_match": np.array(contains, dtype=float),
            "length_gap": (pairs["full"].str.len() - pairs["handle"].str.len()).abs(),
        }
    )
    main = pairs["id_user"].drop_duplicates()
    for name in match.columns:
        suffix = "rate" if name.endswith("_match") else "mean"
        weighted = (match[name] * pairs["share"]).groupby(pairs["id_user"]).sum()
        out[f"holder_email_{name}_{suffix}"] = weighted
        out[f"holder_email_{name}_dom"] = pd.Series(match.loc[main.index, name].values, main.values)

    named = pairs[pairs["holder"] != ""].drop_duplicates("id_user").set_index("id_user")
    out["ehs_holder_tokens_similarity"] = named[["handle_sim_full", "handle_sim_reversed"]].max(
        axis=1
    )
    out["ehs_holder_first_similarity"] = named["handle_sim_first"]
    out["ehs_holder_last_similarity"] = named["handle_sim_last"]

    out = users[["id_user"]].merge(out.reset_index(), on="id_user", how="left").fillna(0)
    return add_payment_interactions(out, tx)


def add_payment_interactions(out: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    by_user = tx.groupby("id_user")
    totals = pd.DataFrame(
        {
            "tx_count": by_user.size(),
            "antifraud_count": by_user["is_antifraud"].sum(),
            "recurring_count": by_user["is_recurring"].sum(),
            "amount_sumsq": (tx["amount"] ** 2).groupby(tx["id_user"]).sum(),
            "fail": by_user["is_fail"].mean(),
            "amount": by_user["amount"].mean(),
        }
    )
    out = out.merge(totals.reset_index(), on="id_user", how="left").fillna(0)
    out["antifraud_rate"] = ratio(out["antifraud_count"], out["tx_count"])
    out["recurring_rate"] = ratio(out["recurring_count"], out["tx_count"])
    for name, left, right in [
        ("entropy_x_fail_rate", "holder_entropy", "fail"),
        ("similarity_x_fail_rate", "holder_email_similarity_dom", "fail"),
        ("similarity_x_amount_mean", "holder_email_similarity_dom", "amount"),
        ("top1_x_fail_rate", "holder_top1_share", "fail"),
        ("placeholder_x_fail_rate", "holder_placeholder_rate", "fail"),
        ("digit_x_antifraud_rate", "holder_digit_rate", "antifraud_rate"),
        ("entropy_x_recurring_rate", "holder_entropy", "recurring_rate"),
        ("alpha_len_x_amount", "holder_alpha_len_mean", "amount"),
    ]:
        out[f"hcc_inter_{name}"] = out[left] * out[right]
    return out.drop(columns=["fail", "amount"])


def common_prefix(left: str, right: str) -> float:
    """Length of the common start, as a share of the longer string."""
    if not left or not right:
        return 0.0
    same = 0
    for a, b in zip(left, right, strict=False):
        if a != b:
            break
        same += 1
    return same / max(len(left), len(right))


def alias_metrics(handle: str, tokens: list[str]) -> dict[str, float]:
    """Compares a handle with the usual ways to build one from a name (jsmith, johns, js)."""
    first, last = tokens[0], tokens[-1]
    initials = "".join(word[0] for word in tokens)
    if len(tokens) == 1:
        aliases = dict.fromkeys(["firstlast", "lastfirst", "firsti_last", "first_lasti"], first)
        aliases["first3last3"] = first[:6]
    else:
        aliases = {
            "firstlast": first + last,
            "lastfirst": last + first,
            "firsti_last": first[0] + last,
            "first_lasti": first + last[0],
            "first3last3": first[:3] + last[:3],
        }
    aliases["initials"] = initials
    exact = {name: float(handle == alias) for name, alias in aliases.items()}
    candidates = list(aliases.values())
    prefix = max(common_prefix(handle, alias) for alias in candidates)
    suffix = max(common_prefix(handle[::-1], alias[::-1]) for alias in candidates)
    best = max(similarity(handle, alias) for alias in candidates)
    gap = min(abs(len(handle) - len(a)) / max(len(handle), len(a)) for a in candidates)

    def start_share(size: int) -> float:
        long = [word for word in tokens if len(word) >= size]
        return sum(word[:size] in handle for word in long) / len(long) if long else 0.0

    covered, ordered, position = 0, 0, 0
    for word in tokens:
        covered += word in handle
        found = handle.find(word, position)
        if found >= 0:
            ordered += 1
            position = found + len(word)
    covered, ordered = covered / len(tokens), ordered / len(tokens)

    any_exact = max(exact.values())
    score = max(any_exact, prefix, suffix, covered, ordered, best)
    longer = ["firstlast", "lastfirst", "firsti_last", "first_lasti"]
    return {
        "any_exact_match": any_exact,
        **{f"{name}_exact": value for name, value in exact.items()},
        "exact_match_count": sum(exact.values()),
        "initials_only": float(exact["initials"] == 1 and not any(exact[n] for n in longer)),
        "best_prefix_ratio": prefix,
        "best_suffix_ratio": suffix,
        "token_coverage": covered,
        "ordered_token_coverage": ordered,
        "prefix2_share": start_share(2),
        "prefix3_share": start_share(3),
        "min_length_gap": gap,
        "best_candidate_similarity": best,
        "alias_score": score,
        "no_alias": float(any_exact == 0 and score < 0.6 and start_share(2) < 0.5),
        "strong_alias": float(score >= 0.85),
        "overlap_signal": max(prefix, suffix, covered, ordered),
    }


def alias_features(users: pd.DataFrame, pairs: pd.DataFrame, own: pd.DataFrame) -> pd.DataFrame:
    """`own` must hold fail_rate, amount_mean, recurring_rate and unique_holders."""
    pairs = pairs[pairs["holder"] != ""].reset_index(drop=True)
    metrics = pd.DataFrame(
        [alias_metrics(h, t) for h, t in zip(pairs["handle"], pairs["tokens"], strict=True)]
    )
    ids = pairs["id_user"]
    share = pairs["tx_count"] / pairs.groupby("id_user")["tx_count"].transform("sum")
    mean = metrics.mul(share, axis=0).groupby(ids).sum()
    peak = metrics.groupby(ids).max()
    main = metrics[~ids.duplicated()].set_index(ids[~ids.duplicated()])

    out = pd.DataFrame(index=mean.index)
    for name in ["any_exact_match", *[c for c in metrics if c.endswith("_exact")]]:
        out[f"heap_{name}_rate"] = mean[name]
    for name in ["initials_only", "strong_alias", "no_alias"]:
        out[f"heap_{name}_share"] = mean[name]
    for name in [
        "exact_match_count",
        "best_prefix_ratio",
        "best_suffix_ratio",
        "token_coverage",
        "ordered_token_coverage",
        "prefix2_share",
        "prefix3_share",
        "min_length_gap",
        "best_candidate_similarity",
        "alias_score",
    ]:
        out[f"heap_{name}_mean"] = mean[name]
        out[f"heap_{name}_max"] = peak[name]
    for name in ["any_exact_match", "initials_exact", "firstlast_exact", "overlap_signal"]:
        out[f"heap_{name}_dom"] = main[name]
    cards = pairs["card_count"].groupby(ids)
    strong = metrics["strong_alias"]
    out["heap_alias_score_std"] = metrics["alias_score"].groupby(ids).std()
    out["heap_alias_supported_holder_count"] = strong.groupby(ids).sum()
    out["heap_alias_card_count_mean"] = cards.mean()
    out["heap_alias_card_count_max"] = cards.max()
    supported = (pairs["card_count"] * strong).groupby(ids).sum()
    out["heap_alias_supported_card_share"] = supported / cards.mean().clip(lower=1)
    out["heap_dom_holder_share"] = share.groupby(ids).max()
    out["heap_multi_holder_instability"] = peak["alias_score"] - mean["alias_score"]
    out["heap_alias_score_gap"] = peak["alias_score"] - mean["any_exact_match"]

    base = own.set_index("id_user").loc[out.index]
    out["heap_inter_noalias_x_fail_rate"] = mean["no_alias"] * base["fail_rate"]
    out["heap_inter_gap_x_fail_rate"] = mean["min_length_gap"] * base["fail_rate"]
    out["heap_inter_initials_only_x_unique_holders"] = (
        mean["initials_only"] * base["unique_holders"]
    )
    out["heap_inter_overlap_x_amount_mean"] = mean["overlap_signal"] * base["amount_mean"]
    out["heap_inter_exact_x_recurring_rate"] = mean["any_exact_match"] * base["recurring_rate"]
    return users[["id_user"]].merge(out.reset_index(), on="id_user", how="left").fillna(0)
