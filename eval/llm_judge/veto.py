"""Deterministic post-checks applied on top of a judge CORRECT verdict (validated on val + 6k bench)."""
import re, difflib
def _clean(x):
    return re.sub(r'\\text\{([^{}]*)\}', r'\1', str(x)).lower()
def _n(x):
    return re.sub(r'[^a-z0-9]+', '', _clean(x))
def _toks(x):
    return re.findall(r'[a-z0-9]+', _clean(x))
def veto(response, final):
    b = re.findall(r'\\boxed\{([^{}]*)\}', response)
    if not b:
        return None
    box = b[-1]
    if len(_toks(box)) <= 8 and (re.search(r'\bor\b', box, re.I) or re.search(r'[A-Za-z]\s*/\s*[A-Za-z]', box)):
        return 'hedge_in_box'
    nb, nf = _n(box), _n(final or '')
    if not nb or not nf or nb in nf or nf in nb:
        return None
    if difflib.SequenceMatcher(None, nb, nf).ratio() >= 0.75:
        return None
    ft, bt = _toks(final), set(_toks(box))
    if ft and sum(t in bt for t in ft) / len(ft) >= 0.6:
        return None
    return 'final_differs_from_box'
