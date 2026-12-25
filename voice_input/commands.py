"""Голосовые команды пунктуации и удаления текста.

Фразы вроде «поставить точку» превращаются в соответствующий символ, а команды
«удалить N символов / N слов» удаляют часть уже накопленного текста слева.
Команды применяются к черновику и к итоговому тексту, поэтому результат виден
уже при диктовке. Обычный текст без таких фраз возвращается без изменений.

Команды с явным количеством («удалить 2 слова», «удалить 5 символов») и
единицей без числа («удалить слово») срабатывают в любом месте текста. Одиночное
«удалить» без уточнения, «удалить всё/весь текст/текст» и «удалить все слова /
все символы» считаются командой только в конце наговорённого текста: так
обычная фраза «я хочу удалить файл» не превращается в «я хочу файл».
"""

from __future__ import annotations

import re

__all__ = ["apply_voice_commands"]

# Знаки препинания, после которых в русском тексте обычно ставится пробел.
_SPACED_SYMBOLS = frozenset(".,;:?!")
# Перед этими знаками пробел не нужен.
_SPACE_BEFORE_NEXT = ".,;:!?…)]}\"'»"

# Перед командой-знаком препинания убираем и знак, который распознаватель мог
# поставить на паузе («Привет, поставить точку» → «Привет.»).
_LEAD_ALL = r"[ \t]*[.,;:!?…]*[ \t]*"
# Для переноса строки, дефиса и тире сохраняем завершающие знаки предложения и
# двоеточие («Привет. Перенос строки» → «Привет.\n», «Скажи: новая строка» →
# «Скажи:\n»), убирая только запятую, которую распознаватель мог поставить на паузе.
_LEAD_SOFT = r"[ \t]*,?[ \t]*"
# После самой команды распознаватель мог поставить любой знак — он относится к
# команде, а не к тексту.
_TRAIL = r"[ \t]*[.,;:!?…]*[ \t]*"

# Порядок правил важен: составные команды идут раньше «поставить точку».
_RULES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        (
            "поставить точку с запятой",
            "поставь точку с запятой",
            "поставьте точку с запятой",
        ),
        ";",
        _LEAD_ALL,
    ),
    (
        (
            "поставить вопросительный знак",
            "поставь вопросительный знак",
            "поставьте вопросительный знак",
        ),
        "?",
        _LEAD_ALL,
    ),
    (
        (
            "поставить восклицательный знак",
            "поставь восклицательный знак",
            "поставьте восклицательный знак",
        ),
        "!",
        _LEAD_ALL,
    ),
    (
        ("поставить двоеточие", "поставь двоеточие", "поставьте двоеточие"),
        ":",
        _LEAD_ALL,
    ),
    (
        ("поставить запятую", "поставь запятую", "поставьте запятую"),
        ",",
        _LEAD_ALL,
    ),
    (
        ("поставить тире", "поставь тире", "поставьте тире"),
        " — ",
        _LEAD_SOFT,
    ),
    (
        (
            "поставить дефис",
            "поставь дефис",
            "поставьте дефис",
            "ставить дефис",
        ),
        "-",
        _LEAD_SOFT,
    ),
    (
        (
            "поставить точку",
            "поставь точку",
            "поставьте точку",
            "ставить точку",
        ),
        ".",
        _LEAD_ALL,
    ),
    (
        (
            "перенос строки",
            "перенести на новую строку",
            "перевести на новую строку",
            "перейти на новую строку",
            "новая строка",
            "с новой строки",
            "новая строчка",
            "с новой строчки",
        ),
        "\n",
        _LEAD_SOFT,
    ),
)


def _phrase_body(phrases: tuple[str, ...]) -> str:
    # Длинные фразы раньше коротких: «поставить точку с запятой» не должно
    # сработать как «поставить точку».
    ordered = sorted(phrases, key=len, reverse=True)
    return "|".join(
        r"[ \t]+".join(re.escape(word) for word in phrase.split())
        for phrase in ordered
    )


def _build_pattern() -> re.Pattern[str]:
    branches = []
    for index, (phrases, _symbol, leading) in enumerate(_RULES):
        body = _phrase_body(phrases)
        branches.append(
            rf"(?P<rule{index}>{leading}(?<!\w)(?:{body})(?!\w){_TRAIL})"
        )
    return re.compile("|".join(branches), re.IGNORECASE)


_PATTERN = _build_pattern()
_REPLACEMENTS = tuple(symbol for _phrases, symbol, _leading in _RULES)

# --- Команда «удалить» -------------------------------------------------------
# Формы: «удалить 5 символов», «удали две буквы», «удалить одно слово»,
# «удалить слово», «удалить» (одно последнее слово), «удалить всё/текст».
# Число принимается цифрами или русскими словами до 999 (для простоты — суммой
# разрядов без тысяч: «двадцать один», «сто два»).
_NUMBER_WORD = (
    r"(?:ноль|нуль|один|одна|одно|одну|два|две|три|четыре|пять|шесть|семь|"
    r"восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|"
    r"пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|"
    r"девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|"
    r"восемьсот|девятьсот)"
)
_NUMBER_TOKEN = rf"(?:\d+|{_NUMBER_WORD}(?!\w))"
_NUMBER_PHRASE = rf"{_NUMBER_TOKEN}(?:[ \t]+{_NUMBER_TOKEN}){{0,2}}"
_CHAR_UNIT = (
    r"(?:символ(?:ов|а|ы|ом|ами)?|букв(?:а|ы|у|ой|ами)?|"
    r"знак(?:ов|а|и|ом|ами)?)(?!\w)"
)
_WORD_UNIT = r"слов(?:о|а|ом)?(?!\w)"
_ALL_UNIT = (
    rf"(?:вс[её][ \t]+(?:{_WORD_UNIT}|{_CHAR_UNIT})|"
    rf"вс[её](?!\w)|весь[ \t]+текст(?!\w)|текст(?!\w))"
)
_UNIT = rf"(?:{_ALL_UNIT}|{_CHAR_UNIT}|{_WORD_UNIT})"
_DELETE_VERB = r"удал(?:ить|ите|и|яйте|яй)"
_DELETE_AMOUNT = (
    rf"(?:(?P<delete_count>{_NUMBER_PHRASE})[ \t]+(?P<delete_unit>{_UNIT})"
    rf"|(?P<delete_unit_only>{_UNIT}))"
)
_DELETE_PATTERN = re.compile(
    rf"(?P<delete>(?<!\w){_DELETE_VERB}(?!\w)"
    rf"(?:[ \t]*[,:]?[ \t]*{_DELETE_AMOUNT})?{_TRAIL})",
    re.IGNORECASE,
)

_NUM_UNITS = {
    "ноль": 0, "нуль": 0,
    "один": 1, "одна": 1, "одно": 1, "одну": 1, "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
    "восемь": 8, "девять": 9,
}
_NUM_TEENS = {
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
}
_NUM_TENS = {
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
}
_NUM_HUNDREDS = {
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
    "восемьсот": 800, "девятьсот": 900,
}
_NUM_VALUES = {**_NUM_UNITS, **_NUM_TEENS, **_NUM_TENS, **_NUM_HUNDREDS}


def _parse_number(raw: str) -> int | None:
    raw = raw.strip().lower()
    if raw.isdigit():
        return int(raw)
    total = 0
    for token in raw.split():
        value = _NUM_VALUES.get(token)
        if value is None:
            return None
        total += value
    return total


def _unit_kind(unit_raw: str) -> str:
    low = unit_raw.lower()
    if low.startswith("вс") or low.endswith("текст"):
        return "all"
    if low.startswith(("символ", "букв", "знак")):
        return "char"
    return "word"


def _delete_spec(match: re.Match[str]) -> tuple[int, str]:
    unit_raw = match.group("delete_unit") or match.group("delete_unit_only")
    if unit_raw is None:
        return 1, "word"
    kind = _unit_kind(unit_raw)
    count_raw = match.group("delete_count")
    if count_raw is None:
        return 1, kind
    count = _parse_number(count_raw)
    if count is None:
        return 1, kind
    return count, kind


def _delete_tail(text: str, count: int, kind: str) -> str:
    if kind == "all":
        return ""
    if count <= 0 or not text:
        return text
    if kind == "char":
        if count >= len(text):
            return ""
        return text[:-count].rstrip()

    # Слова считаются по пробельным разделителям: удаляем count последних слов
    # вместе с пробелами/переносами перед ними (знаки препинания остаются частью
    # слова).
    end = len(text)
    for _ in range(count):
        while end > 0 and text[end - 1].isspace():
            end -= 1
        if end == 0:
            break
        while end > 0 and not text[end - 1].isspace():
            end -= 1
    return text[:end].rstrip()


def _apply_delete(out: str, match: re.Match[str], rest: str) -> str:
    count, kind = _delete_spec(match)
    result = _delete_tail(out.rstrip(), count, kind)
    if (
        result
        and rest
        and not result[-1].isspace()
        and not rest[0].isspace()
        and rest[0] not in _SPACE_BEFORE_NEXT
    ):
        result += " "
    return result


def _find_next_delete(text: str, pos: int) -> re.Match[str] | None:
    """Ищет следующую команду удаления, пропуская неоднозначные фразы.

    Одиночное «удалить» без количества/единицы и команды «удалить всё» /
    «удалить весь текст» / «удалить все слова» / «удалить все символы» считаются
    командой только если после них в тексте больше ничего нет. Иначе это обычная
    фраза — её оставляем как есть и ищем следующую команду.
    """
    search = pos
    while True:
        match = _DELETE_PATTERN.search(text, search)
        if match is None:
            return None
        unit_raw = match.group("delete_unit") or match.group("delete_unit_only")
        is_bare = unit_raw is None
        ambiguous_all = unit_raw is not None and _unit_kind(unit_raw) == "all"
        if (is_bare or ambiguous_all) and text[match.end() :].strip():
            search = match.start() + 1
            continue
        return match


def _replace(match: re.Match[str], following: str = "") -> str:
    index = int(match.lastgroup.removeprefix("rule"))  # type: ignore[union-attr]
    symbol = _REPLACEMENTS[index]
    if (
        symbol in _SPACED_SYMBOLS
        and following
        and not following.isspace()
        and following not in _SPACE_BEFORE_NEXT
    ):
        return symbol + " "
    return symbol


def apply_voice_commands(text: str) -> str:
    """Заменяет произнесённые команды пунктуации и удаления.

    Команды удаления действуют на уже накопленный текст слева от команды:
    «удалить 5 символов», «удалить одно слово», «удалить два слова»,
    «удалить» (одно слово в конце фразы), «удалить всё». Функция идемпотентна:
    повторное применение к уже обработанному тексту ничего не меняет. Если
    команд в тексте нет, возвращает его без изменений (включая пробелы).
    """
    if not text:
        return text

    out = ""
    pos = 0
    changed = False
    while True:
        punct = _PATTERN.search(text, pos)
        delete = _find_next_delete(text, pos)
        if punct is None and delete is None:
            break
        if delete is not None and (punct is None or delete.start() < punct.start()):
            out += text[pos : delete.start()]
            out = _apply_delete(out, delete, text[delete.end() :])
            pos = delete.end()
        else:
            assert punct is not None
            out += text[pos : punct.start()]
            out = out.rstrip(" \t")
            out += _replace(punct, text[punct.end() : punct.end() + 1])
            pos = punct.end()
        changed = True
    if not changed:
        return text
    out += text[pos:]
    return out.strip(" \t")
