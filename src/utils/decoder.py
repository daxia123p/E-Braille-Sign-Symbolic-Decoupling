#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Canonical CTC Decoding and UEB-2024 Rescoring Utilities (src/utils/decoder.py).

Implements:
- levenshtein: Character/cell-level Levenshtein edit distance.
- ctc_greedy_decode_batch / ctc_greedy_decode: Argmax CTC collapse decoding.
- extract_beam_candidates: Exact Hannun-style CTC prefix beam search returning log-probability candidates.
- rescore_beam_candidates: Length-normalized and optional lexicon-weighted candidate rescoring + UEB-2024 parsing.
- ctc_prefix_beam_search_single: Single-call convenience wrapper over prefix beam search + rescoring.
"""

import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch

from .ueb_translator import braille_cells_to_english


def levenshtein(s1: str, s2: str) -> int:
    """Compute exact Levenshtein edit distance between two strings."""
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        c1 = s1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if c1 == s2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def ctc_greedy_decode_batch(logits: torch.Tensor, idx2tok: Dict[int, str]) -> List[str]:
    """
    Collapse-and-deduplicate CTC greedy decoding for logits of shape (T, B, C).
    Index 0 is reserved for CTC blank.
    """
    preds = torch.argmax(logits, dim=2).permute(1, 0).cpu().numpy()
    decoded = []
    for seq in preds:
        out = []
        prev = 0
        for p in seq:
            p_int = int(p)
            if p_int != 0 and p_int != prev:
                out.append(idx2tok.get(p_int, ""))
            prev = p_int
        decoded.append("".join(out))
    return decoded


ctc_greedy_decode = ctc_greedy_decode_batch


def extract_beam_candidates(
    logits_single: torch.Tensor,
    idx2tok: Dict[int, str],
    beam_width: int = 40,
) -> List[Tuple[str, float]]:
    """
    Run CTC prefix beam search on a single sequence tensor of shape (T, 1, C)
    and return the top-beam_width (raw_token_str, log_prob) candidates.
    """
    if logits_single.ndim != 3 or logits_single.size(1) != 1:
        raise ValueError(f"extract_beam_candidates expects shape (T, 1, C), got {tuple(logits_single.shape)}")
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    probs = torch.softmax(logits_single.float(), dim=-1)[:, 0, :].detach().cpu().numpy()
    t_steps, _ = probs.shape

    beam = {(): (1.0, 0.0)}
    for t in range(t_steps):
        frame_probs = probs[t]
        active_classes = np.where(frame_probs >= 1e-4)[0]
        if len(active_classes) == 0:
            active_classes = np.array([int(np.argmax(frame_probs))])

        next_beam = {}
        for prefix, (p_b, p_nb) in beam.items():
            p_total = p_b + p_nb
            for c_np in active_classes:
                c = int(c_np)
                p_c = float(frame_probs[c])
                if c == 0:
                    n_b, n_nb = next_beam.get(prefix, (0.0, 0.0))
                    next_beam[prefix] = (n_b + p_total * p_c, n_nb)
                else:
                    tok = idx2tok.get(c, "")
                    new_prefix = prefix + (tok,)
                    if len(prefix) > 0 and prefix[-1] == tok:
                        n_b, n_nb = next_beam.get(new_prefix, (0.0, 0.0))
                        next_beam[new_prefix] = (n_b, n_nb + p_b * p_c)
                        n_b2, n_nb2 = next_beam.get(prefix, (0.0, 0.0))
                        next_beam[prefix] = (n_b2, n_nb2 + p_nb * p_c)
                    else:
                        n_b, n_nb = next_beam.get(new_prefix, (0.0, 0.0))
                        next_beam[new_prefix] = (n_b, n_nb + p_total * p_c)

        sorted_beam = sorted(next_beam.items(), key=lambda x: x[1][0] + x[1][1], reverse=True)
        beam = dict(sorted_beam[:beam_width])

    candidates = []
    for prefix, (p_b, p_nb) in beam.items():
        raw_str = "".join(prefix)
        raw_score = math.log(p_b + p_nb + 1e-12)
        candidates.append((raw_str, raw_score))
    return candidates


def rescore_beam_candidates(
    candidates: List[Tuple[str, float]],
    target_mode: str,
    lexicon: Optional[Set[str]] = None,
    length_penalty: float = 0.0,
    lm_weight: float = 0.0,
) -> Tuple[str, str]:
    """
    Rescore extracted CTC candidates with length normalization and optional
    case-insensitive lexicon bonus after deterministic UEB-2024 parsing.
    """
    if not candidates:
        return "", ""
    lex = lexicon if lexicon is not None else set()
    best_eng = ""
    best_raw = candidates[0][0]
    best_score = -float("inf")

    for raw_str, raw_score in candidates:
        eng_cand = braille_cells_to_english(raw_str) if target_mode == "braille_cell_65" else raw_str
        length_val = max(len(eng_cand), 1)
        norm_score = raw_score / (length_val ** length_penalty) if length_penalty > 0.0 else raw_score
        bonus = lm_weight if (lex and eng_cand.lower() in lex) else 0.0
        total_score = norm_score + bonus

        if total_score > best_score:
            best_score = total_score
            best_eng = eng_cand
            best_raw = raw_str

    return best_eng, best_raw


def ctc_prefix_beam_search_single(
    logits_single: torch.Tensor,
    idx2tok: Dict[int, str],
    target_mode: str,
    lexicon: Optional[Set[str]] = None,
    beam_width: int = 20,
    lm_weight: float = 0.0,
    length_penalty: float = 0.0,
) -> Tuple[str, str]:
    """
    Exact CTC prefix beam search + optional lexicon rescoring for logits of shape (T, 1, C).
    Returns (decoded_english, raw_token_sequence).
    """
    candidates = extract_beam_candidates(logits_single, idx2tok, beam_width=beam_width)
    return rescore_beam_candidates(
        candidates,
        target_mode=target_mode,
        lexicon=lexicon,
        length_penalty=length_penalty,
        lm_weight=lm_weight,
    )
