from __future__ import annotations

import difflib
import re


def normalize_text(text: str) -> str:
    lowered = text.lower().replace("ё", "е")
    cleaned = re.sub(r"[^a-zа-я0-9\s]", " ", lowered)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def contains_wake_phrase(text: str, wake_phrases: list[str]) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False

    normalized_phrases = [normalize_text(item) for item in wake_phrases]
    for phrase in normalized_phrases:
        if phrase and phrase in normalized:
            return True

    tokens = normalized.split()
    for token in tokens:
        for phrase in normalized_phrases:
            phrase_tokens = phrase.split()
            if len(phrase_tokens) != 1:
                continue
            if difflib.SequenceMatcher(None, token, phrase).ratio() >= 0.8:
                return True
    return False


def extract_command_after_wake(text: str, wake_phrases: list[str]) -> str:
    normalized = normalize_text(text)
    for phrase in wake_phrases:
        marker = normalize_text(phrase)
        if marker and marker in normalized:
            idx = normalized.find(marker)
            tail = normalized[idx + len(marker) :].strip()
            if tail:
                return tail
    return ""


def contains_stop_phrase(text: str, stop_phrases: list[str]) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    normalized_stop = [normalize_text(item) for item in stop_phrases if item.strip()]
    tokens = set(normalized.split())
    for phrase in normalized_stop:
        if not phrase:
            continue
        if " " in phrase:
            if phrase in normalized:
                return True
        elif phrase in tokens:
            return True
    return False
