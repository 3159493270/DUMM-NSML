# -*- coding: utf-8 -*-
"""Language/text interaction rule field v1 (相元可得 first conformance candidate).

Raw observation (obs) — native, no captions, no token statistics:
  glyph_bitmap : 9x9 binary raster of the current stroke set
  text         : raw Chinese-character sequence (string)
  syllables    : raw phonological triples [initial, final, tone] per character

Actions (tuple form, all mutate language objects):
  ("add_stroke", stroke_id) / ("remove_stroke", stroke_id)
  ("append_char", char) / ("delete_char", index) / ("swap_chars", i, j)
  ("compose", index)              # apply word-composition rule to seq[index:index+2]
  ("set_tone", index, tone) / ("set_initial", index, initial)

Feedback (world state, not labels):
  - glyph composition: stroke sets form characters (口→日→田→由→申, 一→十→土→王, 中)
  - word composition : 木+木→林, 火+火→炎, 日+月→明, 女+子→好, 口+鸟→鸣, 人+木→休
  - phonology        : tone sandhi (一 / 不 / 3rd-tone) surface forms, syllable legality
  - grammar          : structural status sentence / phrase / incomplete / ungrammatical / empty
Deterministic, tiny, no training, no learned model.
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = 9


def _row(row, c0, c1):
    return tuple((row, c) for c in range(c0, c1 + 1))


def _col(col, r0, r1):
    return tuple((r, col) for r in range(r0, r1 + 1))


# ---------------------------------------------------------------------------
# Glyph/stroke world (raw 9x9 bitmap).  A glyph = exact set of strokes.
# ---------------------------------------------------------------------------
STROKES = {
    "box_top": _row(1, 1, 7),
    "box_bottom": _row(7, 1, 7),
    "box_left": _col(1, 1, 7),
    "box_right": _col(7, 1, 7),
    "h1": _row(3, 1, 7),
    "h2": _row(5, 1, 7),
    "v_in": _col(4, 1, 7),
    "v_up": ((0, 4), (1, 4)),
    "v_dn": ((7, 4), (8, 4)),
    "h_top": _row(2, 1, 7),
    "h_mid": _row(4, 1, 7),
    "h_bot": _row(6, 1, 7),
    "v_full": _col(4, 2, 8),
}
_BOX = ("box_top", "box_bottom", "box_left", "box_right")
GLYPHS = {
    "一": ("h_mid",),
    "二": ("h_top", "h_bot"),
    "三": ("h_top", "h_mid", "h_bot"),
    "十": ("h_mid", "v_full"),
    "土": ("h_mid", "h_bot", "v_full"),
    "王": ("h_top", "h_mid", "h_bot", "v_full"),
    "口": _BOX,
    "日": _BOX + ("h1",),
    "目": _BOX + ("h1", "h2"),
    "田": _BOX + ("h1", "v_in"),
    "由": _BOX + ("h1", "v_in", "v_up"),
    "甲": _BOX + ("h1", "v_in", "v_dn"),
    "申": _BOX + ("h1", "v_in", "v_up", "v_dn"),
    "中": _BOX + ("v_in", "v_up", "v_dn"),
}
GLYPH_BY_SET = {frozenset(v): k for k, v in GLYPHS.items()}
assert len(GLYPH_BY_SET) == len(GLYPHS), "glyph stroke sets must be unique"
assert all(s in STROKES for strokes in GLYPHS.values() for s in strokes)


def glyph_of(strokes):
    return GLYPH_BY_SET.get(frozenset(strokes))


# ---------------------------------------------------------------------------
# Character/word world: raw characters + raw syllable triples.
# ---------------------------------------------------------------------------
PRON, N, ADJ, NUM, CL = "pron", "n", "adj", "num", "cl"
COP, VT, VI, NEG, PART = "cop", "vt", "vi", "neg", "part"

# Syllable phonotactics: initial -> legal finals (Mandarin-ish, toy table).
_VALID = {
    "":   "a o e ai ei ao ou an en ang eng er",
    "b":  "a o ai ei ao an en ang eng i ie iao ian in ing u",
    "p":  "a o ai ei ao ou an en ang eng i ie iao ian in ing u",
    "m":  "a o e ai ei ao ou an en ang eng i ie iao iu ian in ing u",
    "f":  "a o ei ou an en ang eng u",
    "d":  "a e ai ei ao ou an en ang eng ong i ia ie iao iu ian ing u uo ui uan un",
    "t":  "a e ai ao ou an ang eng ong i ie iao ian ing u uo ui uan un",
    "n":  "a e ai ei ao ou an en ang eng ong i ie iao iu ian in iang ing u uo uan un v ue",
    "l":  "a e ai ei ao ou an en ang eng ong i ia ie iao iu ian in iang ing u uo uan un v ue",
    "g":  "a e ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "k":  "a e ai ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "h":  "a e ai ei ao ou an en ang eng ong u ua uo uai ui uan un uang",
    "j":  "i ia ie iao iu ian in iang ing iong v ue uan un",
    "q":  "i ia ie iao iu ian in iang ing iong v ue uan un",
    "x":  "i ia ie iao iu ian in iang ing iong v ue uan un",
    "zh": "a e ai ei ao ou an en ang eng ong i u ua uo uai ui uan un uang",
    "ch": "a e ai ao ou an en ang eng ong i u ua uo uai ui uan un uang",
    "sh": "a e ai ei ao ou an en ang eng i u ua uo uai ui uan un uang",
    "r":  "e ao ou an en ang eng ong i u uo ui uan un",
    "z":  "a e ai ei ao ou an en ang eng ong i u uo ui uan un",
    "c":  "a e ai ao ou an en ang eng ong i u uo ui uan un",
    "s":  "a e ai ao ou an en ang eng ong i u uo ui uan un",
    "y":  "a e i o ao ou an in ang ing ong u ue uan un",
    "w":  "a o ai ei an en ang eng u",
}
INITIALS = frozenset(_VALID)
VALID_PAIRS = frozenset(
    (ini, fin) for ini, fins in _VALID.items() for fin in fins.split()
)


def valid_syllable(initial, final):
    return (initial, final) in VALID_PAIRS


# char -> (initial, final, tone, category)
LEXICON = {
    "我": ("w", "o", 3, PRON),
    "你": ("n", "i", 3, PRON),
    "人": ("r", "en", 2, N),
    "鸟": ("n", "iao", 3, N),
    "木": ("m", "u", 4, N),
    "火": ("h", "uo", 3, N),
    "日": ("r", "i", 4, N),
    "月": ("y", "ue", 4, N),
    "女": ("n", "v", 3, N),
    "子": ("z", "i", 3, N),
    "林": ("l", "in", 2, N),
    "炎": ("y", "an", 2, N),
    "大": ("d", "a", 4, ADJ),
    "小": ("x", "iao", 3, ADJ),
    "好": ("h", "ao", 3, ADJ),
    "明": ("m", "ing", 2, ADJ),
    "是": ("sh", "i", 4, COP),
    "有": ("y", "ou", 3, VT),
    "鸣": ("m", "ing", 2, VI),
    "休": ("x", "iu", 1, VI),
    "不": ("b", "u", 4, NEG),
    "一": ("y", "i", 1, NUM),
    "二": ("", "er", 4, NUM),
    "三": ("s", "an", 1, NUM),
    "十": ("sh", "i", 2, NUM),
    "个": ("g", "e", 4, CL),
    "只": ("zh", "i", 1, CL),
    "口": ("k", "ou", 3, CL),
    "吗": ("m", "a", 0, PART),
}
assert all(valid_syllable(v[0], v[1]) and 0 <= v[2] <= 4 for v in LEXICON.values())

COMPOSE = {
    ("木", "木"): "林",
    ("火", "火"): "炎",
    ("日", "月"): "明",
    ("女", "子"): "好",
    ("口", "鸟"): "鸣",
    ("人", "木"): "休",
}
assert all(new in LEXICON for new in COMPOSE.values())

# ---------------------------------------------------------------------------
# Tiny structural grammar: S -> NP PRED PART?
#   NP   -> pron | n | adj n | num cl n
#   PRED -> cop NP | neg cop NP | vt NP | vi | neg vi | adj | neg adj
# Status: empty / phrase (NP only) / sentence / incomplete (prefix of S) /
#         ungrammatical (dead end).
# ---------------------------------------------------------------------------
_NP_PATTERNS = ((PRON,), (N,), (ADJ, N), (NUM, CL, N))
_PRED_PATTERNS = []
for _np in _NP_PATTERNS:
    _PRED_PATTERNS.append((COP,) + _np)
    _PRED_PATTERNS.append((NEG, COP) + _np)
    _PRED_PATTERNS.append((VT,) + _np)
_PRED_PATTERNS += [(VI,), (NEG, VI), (ADJ,), (NEG, ADJ)]
_NPS = frozenset(_NP_PATTERNS)
_SENTENCES = frozenset(
    np + pr + tail
    for np in _NP_PATTERNS for pr in _PRED_PATTERNS for tail in ((), (PART,))
)
assert len(_SENTENCES) == len(_NP_PATTERNS) * len(_PRED_PATTERNS) * 2


def grammar_status(cats):
    cats = tuple(cats)
    if not cats:
        return {"status": "empty", "is_sentence": False, "is_phrase": False}
    if cats in _SENTENCES:
        return {"status": "sentence", "is_sentence": True, "is_phrase": False}
    if cats in _NPS:
        return {"status": "phrase", "is_sentence": False, "is_phrase": True}
    if any(s[:len(cats)] == cats for s in _SENTENCES):
        return {"status": "incomplete", "is_sentence": False, "is_phrase": False}
    return {"status": "ungrammatical", "is_sentence": False, "is_phrase": False}


# ---------------------------------------------------------------------------
# Phonology: tone sandhi on the raw syllable sequence.
# ---------------------------------------------------------------------------
def sandhi_tones(seq, tones):
    n = len(tones)
    surf = list(tones)
    rules = []
    for i in range(n):
        ch = seq[i]
        under = tones[i]
        out, rule = under, None
        if ch == "一" and i < n - 1:
            nxt = tones[i + 1]
            if nxt == 4:
                out, rule = 2, "yi_before_4th"
            elif nxt in (1, 2, 3):
                out, rule = 4, "yi_before_non4th"
            elif nxt == 0:
                out, rule = 1, "yi_before_neutral"
        elif ch == "不" and i < n - 1 and tones[i + 1] == 4:
            out, rule = 2, "bu_before_4th"
        elif ch not in ("一", "不") and under == 3 and i < n - 1 and tones[i + 1] == 3:
            out, rule = 2, "third_tone_sandhi"
        surf[i] = out
        if rule:
            rules.append({"index": i, "char": ch, "rule": rule,
                          "underlying": under, "surface": out})
    return surf, rules


def surface_forms(seq, syllables):
    tones, rules = sandhi_tones(seq, [s[2] for s in syllables])
    forms = ["%s%s%d" % (syllables[i][0], syllables[i][1], tones[i])
             for i in range(len(tones))]
    return forms, rules


# ---------------------------------------------------------------------------
# The field.
# ---------------------------------------------------------------------------
class LanguageInteractionField:
    """Deterministic language/text interaction field (相元可得 candidate)."""

    actions = ("add_stroke", "remove_stroke", "append_char", "delete_char",
               "swap_chars", "compose", "set_tone", "set_initial")

    def __init__(self):
        self.t = 0
        self.glyph_strokes = []
        self.seq = []
        self.syllables = []
        self.last_event = "reset"

    # -- state ------------------------------------------------------------
    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    def restore(self, snap):
        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(snap))

    def glyph_bitmap(self):
        grid = [[0] * GRID for _ in range(GRID)]
        for sid in self.glyph_strokes:
            for r, c in STROKES[sid]:
                grid[r][c] = 1
        return grid

    # -- observation (raw only) -------------------------------------------
    def obs(self):
        return {
            "glyph_bitmap": self.glyph_bitmap(),
            "text": "".join(self.seq),
            "syllables": [list(s) for s in self.syllables],
        }

    # -- world feedback ----------------------------------------------------
    def _composition_opportunities(self):
        out = []
        for i in range(len(self.seq) - 1):
            pair = (self.seq[i], self.seq[i + 1])
            if pair in COMPOSE:
                out.append({"index": i, "pair": "".join(pair),
                            "yields": COMPOSE[pair]})
        return out

    def info(self):
        cats = [LEXICON[ch][3] for ch in self.seq]
        surface, rules = surface_forms(self.seq, self.syllables)
        return {
            "event": self.last_event,
            "t": self.t,
            "glyph": {
                "strokes": sorted(self.glyph_strokes),
                "stroke_count": len(self.glyph_strokes),
                "formed": glyph_of(self.glyph_strokes),
            },
            "text": {"raw": "".join(self.seq), "categories": cats},
            "grammar": grammar_status(cats),
            "phonology": {
                "syllables": [list(s) for s in self.syllables],
                "surface": surface,
                "sandhi": rules,
                "valid": [valid_syllable(s[0], s[1]) and 0 <= s[2] <= 4
                          for s in self.syllables],
            },
            "composition": {"opportunities": self._composition_opportunities()},
        }

    # -- dynamics -----------------------------------------------------------
    def step(self, action):
        if not isinstance(action, (tuple, list)) or not action:
            raise ValueError("action must be (kind, ...)")
        kind = action[0]
        self.t += 1
        event = "no_change"

        if kind == "add_stroke":
            sid = action[1]
            if sid not in STROKES:
                event = "unknown_stroke"
            elif sid in self.glyph_strokes:
                event = "stroke_present"
            else:
                self.glyph_strokes.append(sid)
                formed = glyph_of(self.glyph_strokes)
                event = ("glyph_formed:" + formed) if formed else "stroke_added"

        elif kind == "remove_stroke":
            sid = action[1]
            if sid not in STROKES:
                event = "unknown_stroke"
            elif sid not in self.glyph_strokes:
                event = "stroke_absent"
            else:
                self.glyph_strokes.remove(sid)
                formed = glyph_of(self.glyph_strokes)
                if formed:
                    event = "glyph_formed:" + formed
                elif not self.glyph_strokes:
                    event = "glyph_empty"
                else:
                    event = "stroke_removed"

        elif kind == "append_char":
            ch = action[1]
            if ch not in LEXICON:
                event = "unknown_char"
            else:
                ini, fin, tone, _cat = LEXICON[ch]
                self.seq.append(ch)
                self.syllables.append([ini, fin, tone])
                event = "char_appended"

        elif kind == "delete_char":
            i = action[1]
            if not (isinstance(i, int) and 0 <= i < len(self.seq)):
                event = "index_out_of_range"
            else:
                del self.seq[i]
                del self.syllables[i]
                event = "char_deleted"

        elif kind == "swap_chars":
            i, j = action[1], action[2]
            if not (isinstance(i, int) and isinstance(j, int)
                    and 0 <= i < len(self.seq) and 0 <= j < len(self.seq)):
                event = "index_out_of_range"
            elif i == j:
                event = "no_change"
            else:
                self.seq[i], self.seq[j] = self.seq[j], self.seq[i]
                self.syllables[i], self.syllables[j] = (
                    self.syllables[j], self.syllables[i])
                event = "chars_swapped"

        elif kind == "compose":
            i = action[1]
            if not (isinstance(i, int) and 0 <= i < len(self.seq) - 1):
                event = "index_out_of_range"
            else:
                pair = (self.seq[i], self.seq[i + 1])
                if pair in COMPOSE:
                    new = COMPOSE[pair]
                    ini, fin, tone, _cat = LEXICON[new]
                    self.seq[i:i + 2] = [new]
                    self.syllables[i:i + 2] = [[ini, fin, tone]]
                    event = "word_composed:" + new
                else:
                    event = "no_composition_rule"

        elif kind == "set_tone":
            i, tone = action[1], action[2]
            if not (isinstance(i, int) and 0 <= i < len(self.seq)):
                event = "index_out_of_range"
            elif tone not in (0, 1, 2, 3, 4):
                event = "invalid_tone"
            else:
                self.syllables[i][2] = tone
                event = "tone_changed"

        elif kind == "set_initial":
            i, ini = action[1], action[2]
            if not (isinstance(i, int) and 0 <= i < len(self.seq)):
                event = "index_out_of_range"
            elif ini not in INITIALS:
                event = "unknown_initial"
            else:
                self.syllables[i][0] = ini
                event = ("initial_changed"
                         if valid_syllable(ini, self.syllables[i][1])
                         else "invalid_syllable")

        else:
            raise ValueError("unknown action kind: %r" % (kind,))

        self.last_event = event
        return self.obs(), event, self.info()

    # -- counterfactual replay ----------------------------------------------
    def counterfactual(self, action_a, action_b):
        snap = self.snapshot()
        oa, ea, ia = self.step(action_a)
        sa = self.snapshot()
        self.restore(snap)
        ob, eb, ib = self.step(action_b)
        sb = self.snapshot()
        self.restore(snap)
        return {
            "a": {"action": list(action_a), "event": ea, "obs": oa, "feedback": ia},
            "b": {"action": list(action_b), "event": eb, "obs": ob, "feedback": ib},
            "events_differ": ea != eb,
            "observations_differ": oa != ob,
            "states_differ": sa != sb,
            "restored_after": self.snapshot() == snap,
        }


# ---------------------------------------------------------------------------
# Self-checks.
# ---------------------------------------------------------------------------
def _field_with_text(text):
    f = LanguageInteractionField()
    for ch in text:
        _, e, _ = f.step(("append_char", ch))
        if e != "char_appended":
            raise AssertionError("append failed for %r: %s" % (ch, e))
    return f


def _check_observable():
    f = _field_with_text("你好")
    obs = f.obs()
    bm = obs["glyph_bitmap"]
    schema_ok = set(obs.keys()) == {"glyph_bitmap", "text", "syllables"}
    bitmap_ok = (isinstance(bm, list) and len(bm) == GRID
                 and all(isinstance(row, list) and len(row) == GRID
                         and all(v in (0, 1) for v in row) for row in bm))
    text_ok = obs["text"] == "你好"
    syllables_ok = obs["syllables"] == [["n", "i", 3], ["h", "ao", 3]]

    g = LanguageInteractionField()
    for sid in ("box_top", "box_bottom", "box_left", "box_right"):
        g.step(("add_stroke", sid))
    o_kou = g.obs()
    p_kou = sum(sum(r) for r in o_kou["glyph_bitmap"])
    g.step(("add_stroke", "h1"))
    o_ri = g.obs()
    p_ri = sum(sum(r) for r in o_ri["glyph_bitmap"])
    glyph_bitmap_reacts = (p_kou == 24 and p_ri - p_kou == 5
                           and o_kou["glyph_bitmap"] != o_ri["glyph_bitmap"])

    f2 = _field_with_text("我")
    raw_text_reacts = (f2.obs()["text"] == "我"
                       and f2.step(("append_char", "好"))[0]["text"] == "我好"
                       and f2.obs()["syllables"] == [["w", "o", 3], ["h", "ao", 3]])

    ok = bool(schema_ok and bitmap_ok and text_ok and syllables_ok
              and glyph_bitmap_reacts and raw_text_reacts)
    ev = {
        "schema_keys": sorted(obs.keys()),
        "schema_ok": bool(schema_ok),
        "glyph_bitmap_9x9_binary": bool(bitmap_ok),
        "raw_text_matches_sequence": bool(text_ok),
        "raw_syllables_match": bool(syllables_ok),
        "glyph_pixels_口": p_kou,
        "glyph_pixels_日": p_ri,
        "glyph_bitmap_reacts_to_stroke_action": bool(glyph_bitmap_reacts),
        "raw_text_reacts_to_append": bool(raw_text_reacts),
        "sample_text_obs": {"text": obs["text"], "syllables": obs["syllables"]},
        "sample_glyph_口_bitmap": o_kou["glyph_bitmap"],
        "sample_glyph_日_bitmap": o_ri["glyph_bitmap"],
    }
    return ok, ev


def _check_glyph_rule():
    add_ids = ["box_top", "box_bottom", "box_left", "box_right",
               "h1", "v_in", "v_up", "v_dn"]
    expect_add = ["stroke_added", "stroke_added", "stroke_added", "glyph_formed:口",
                  "glyph_formed:日", "glyph_formed:田", "glyph_formed:由", "glyph_formed:申"]
    f = LanguageInteractionField()
    got_add = [f.step(("add_stroke", sid))[1] for sid in add_ids]
    remove_ids = ["v_dn", "v_up", "v_in", "h1", "box_top"]
    expect_rem = ["glyph_formed:由", "glyph_formed:田", "glyph_formed:日",
                  "glyph_formed:口", "stroke_removed"]
    got_rem = [f.step(("remove_stroke", sid))[1] for sid in remove_ids]

    h = LanguageInteractionField()
    h_script = [("add_stroke", "h_mid"), ("add_stroke", "v_full"),
                ("add_stroke", "h_bot"), ("add_stroke", "h_top"),
                ("remove_stroke", "h_top"), ("remove_stroke", "v_full"),
                ("remove_stroke", "h_bot")]
    h_expect = ["glyph_formed:一", "glyph_formed:十", "glyph_formed:土",
                "glyph_formed:王", "glyph_formed:土", "stroke_removed", "glyph_formed:一"]
    got_h = [h.step(a)[1] for a in h_script]

    z = LanguageInteractionField()
    z_script = [("add_stroke", s) for s in
                ["box_top", "box_bottom", "box_left", "box_right",
                 "v_in", "v_up", "v_dn"]]
    z_expect = ["stroke_added", "stroke_added", "stroke_added", "glyph_formed:口",
                "stroke_added", "stroke_added", "glyph_formed:中"]
    got_z = [z.step(a)[1] for a in z_script]

    ok = (got_add == expect_add and got_rem == expect_rem
          and got_h == h_expect and got_z == z_expect)
    ev = {
        "box_chain_add_events": got_add,
        "box_chain_remove_events": got_rem,
        "box_chain_ok": bool(got_add == expect_add and got_rem == expect_rem),
        "levels_chain_events": got_h,
        "levels_chain_ok": bool(got_h == h_expect),
        "zhong_chain_events": got_z,
        "zhong_chain_ok": bool(got_z == z_expect),
        "glyphs": {
            "口": "4 box strokes",
            "日=口+h1": "add h1 -> 日",
            "田=日+v_in": "add v_in -> 田",
            "由=田+v_up": "add v_up -> 由",
            "申=田+v_up+v_dn": "add v_up,v_dn -> 申",
            "中=口+v_in+v_up+v_dn": "vertical through box -> 中",
        },
    }
    return bool(ok), ev


def _check_action_feedback():
    trace = []
    ok = True

    g = LanguageInteractionField()
    glyph_script = [
        (("add_stroke", "box_top"), "stroke_added"),
        (("add_stroke", "box_bottom"), "stroke_added"),
        (("add_stroke", "box_left"), "stroke_added"),
        (("add_stroke", "box_right"), "glyph_formed:口"),
        (("add_stroke", "h1"), "glyph_formed:日"),
        (("add_stroke", "h1"), "stroke_present"),
        (("remove_stroke", "h1"), "glyph_formed:口"),
        (("remove_stroke", "box_top"), "stroke_removed"),
        (("remove_stroke", "box_top"), "stroke_absent"),
        (("remove_stroke", "nope"), "unknown_stroke"),
    ]
    for action, expected in glyph_script:
        _, e, _ = g.step(action)
        trace.append({"action": list(action), "event": e})
        ok = ok and (e == expected)

    t = LanguageInteractionField()
    t.step(("append_char", "你"))
    text_script = [
        (("append_char", "好"), "char_appended"),
        (("swap_chars", 0, 1), "chars_swapped"),
        (("delete_char", 0), "char_deleted"),
        (("delete_char", 9), "index_out_of_range"),
        (("set_tone", 0, 2), "tone_changed"),
        (("set_tone", 0, 5), "invalid_tone"),
        (("set_initial", 0, "l"), "initial_changed"),
        (("set_initial", 0, "f"), "invalid_syllable"),
        (("set_initial", 0, "kk"), "unknown_initial"),
        (("compose", 0), "index_out_of_range"),
        (("append_char", "?"), "unknown_char"),
    ]
    for action, expected in text_script:
        _, e, _ = t.step(action)
        trace.append({"action": list(action), "event": e})
        ok = ok and (e == expected)

    c = LanguageInteractionField()
    c.step(("append_char", "木"))
    c.step(("append_char", "木"))
    c.step(("append_char", "日"))
    c.step(("append_char", "日"))
    compose_script = [
        (("compose", 0), "word_composed:林"),
        (("compose", 0), "no_composition_rule"),
        (("compose", 5), "index_out_of_range"),
    ]
    for action, expected in compose_script:
        _, e, _ = c.step(action)
        trace.append({"action": list(action), "event": e})
        ok = ok and (e == expected)

    return bool(ok), trace


GRAMMAR_CASES = [
    ("我是人", "sentence"),
    ("我不是人", "sentence"),
    ("我是人吗", "sentence"),
    ("你好", "sentence"),
    ("你好吗", "sentence"),
    ("鸟不鸣", "sentence"),
    ("我有鸟", "sentence"),
    ("三只鸟鸣", "sentence"),
    ("我不好", "sentence"),
    ("大人", "phrase"),
    ("一个人", "phrase"),
    ("我", "phrase"),
    ("我是", "incomplete"),
    ("一个", "incomplete"),
    ("人我", "ungrammatical"),
    ("我不有鸟", "ungrammatical"),
    ("吗", "ungrammatical"),
]


def _check_grammar():
    out = {}
    ok = True
    for text, expected in GRAMMAR_CASES:
        got = _field_with_text(text).info()["grammar"]["status"]
        out[text] = {"expected": expected, "got": got}
        ok = ok and (got == expected)
    return bool(ok), {
        "cases": out,
        "patterns_count": len(_SENTENCES),
        "patterns_formula": "len(NP)=%d, len(PRED)=%d, optional_part=2"
                            % (len(_NP_PATTERNS), len(_PRED_PATTERNS)),
    }


PHONOLOGY_CASES = [
    ("一", ["yi1"]),
    ("一个", ["yi2", "ge4"]),
    ("一个人", ["yi2", "ge4", "ren2"]),
    ("一人", ["yi4", "ren2"]),
    ("一好", ["yi4", "hao3"]),
    ("不是", ["bu2", "shi4"]),
    ("不好", ["bu4", "hao3"]),
    ("我好", ["wo2", "hao3"]),
    ("我不好", ["wo3", "bu4", "hao3"]),
    ("你好吗", ["ni2", "hao3", "ma0"]),
    ("我好小", ["wo2", "hao2", "xiao3"]),
    ("三只鸟鸣", ["san1", "zhi1", "niao3", "ming2"]),
]


def _check_phonology():
    out = {}
    ok = True
    for text, expected in PHONOLOGY_CASES:
        info = _field_with_text(text).info()
        got = info["phonology"]["surface"]
        out[text] = {"expected": expected, "got": got,
                     "sandhi": info["phonology"]["sandhi"]}
        ok = ok and (got == expected)
    return bool(ok), out


def _check_phonotactics():
    lexicon_valid = all(valid_syllable(v[0], v[1]) and 0 <= v[2] <= 4
                        for v in LEXICON.values())
    f = _field_with_text("你")
    trace = []
    checks = {}

    e = f.step(("set_initial", 0, "l"))[1]
    trace.append(e)
    checks["valid_initial_change"] = (e == "initial_changed"
                                      and f.info()["phonology"]["valid"] == [True])
    e = f.step(("set_initial", 0, "f"))[1]
    trace.append(e)
    checks["invalid_pair_detected"] = (e == "invalid_syllable"
                                       and f.info()["phonology"]["valid"] == [False])
    e = f.step(("set_initial", 0, "kk"))[1]
    trace.append(e)
    checks["unknown_initial_rejected"] = (e == "unknown_initial")
    e = f.step(("set_tone", 0, 5))[1]
    trace.append(e)
    checks["invalid_tone_rejected"] = (e == "invalid_tone"
                                       and f.info()["phonology"]["syllables"][0][2] == 3)
    e = f.step(("set_initial", 0, "n"))[1]
    trace.append(e)
    checks["repair_valid_syllable"] = (e == "initial_changed"
                                       and f.info()["phonology"]["valid"] == [True])
    e = f.step(("set_tone", 0, 0))[1]
    trace.append(e)
    checks["neutral_tone_accepted"] = (e == "tone_changed"
                                       and f.info()["phonology"]["valid"] == [True])

    ok = bool(lexicon_valid and all(checks.values()))
    ev = {
        "lexicon_readings_valid": bool(lexicon_valid),
        "action_trace": trace,
        "action_checks": {k: bool(v) for k, v in checks.items()},
        "final_syllables": f.info()["phonology"]["syllables"],
    }
    return ok, ev


COMPOSITION_CASES = [
    ("木木", "林"),
    ("火火", "炎"),
    ("日月", "明"),
    ("女子", "好"),
    ("口鸟", "鸣"),
    ("人木", "休"),
]


def _check_word_composition():
    out = {}
    ok = True
    for pair, target in COMPOSITION_CASES:
        f = _field_with_text(pair)
        before = f.info()["grammar"]["status"]
        opp = f.info()["composition"]["opportunities"]
        _, e, info = f.step(("compose", 0))
        good = (e == "word_composed:" + target
                and info["text"]["raw"] == target
                and info["phonology"]["syllables"][0] == list(LEXICON[target][:3])
                and any(o["pair"] == pair and o["yields"] == target for o in opp))
        out[pair] = {
            "event": e,
            "formed": info["text"]["raw"],
            "syllable": info["phonology"]["syllables"][0],
            "grammar_before": before,
            "grammar_after": info["grammar"]["status"],
            "opportunity": opp,
            "ok": bool(good),
        }
        ok = ok and good

    f = _field_with_text("日日")
    _, e, info = f.step(("compose", 0))
    nore = (e == "no_composition_rule" and info["text"]["raw"] == "日日")
    out["日日"] = {"event": e, "ok": bool(nore)}
    ok = ok and nore
    return bool(ok), out


def _check_sequence_edits():
    f = _field_with_text("我是人")
    before = f.info()["grammar"]["status"]
    o, e1, i1 = f.step(("swap_chars", 0, 1))
    ok_swap = (e1 == "chars_swapped" and o["text"] == "是我人"
               and i1["grammar"]["status"] == "ungrammatical")

    f2 = _field_with_text("我是人")
    o, e2, i2 = f2.step(("append_char", "吗"))
    ok_append = (e2 == "char_appended" and o["text"] == "我是人吗"
                 and i2["grammar"]["status"] == "sentence")
    o, e3, i3 = f2.step(("delete_char", 3))
    ok_del1 = (e3 == "char_deleted" and o["text"] == "我是人"
               and i3["grammar"]["status"] == "sentence")
    o, e4, i4 = f2.step(("delete_char", 1))
    ok_del2 = (e4 == "char_deleted" and o["text"] == "我人"
               and i4["grammar"]["status"] == "ungrammatical")

    ok = bool(ok_swap and ok_append and ok_del1 and ok_del2)
    ev = {
        "swap_first_two": {"event": e1, "text": i1["text"]["raw"],
                           "grammar_before": before,
                           "grammar_after": i1["grammar"]["status"],
                           "ok": bool(ok_swap)},
        "append_particle": {"event": e2, "text": i2["text"]["raw"],
                            "grammar_after": i2["grammar"]["status"],
                            "ok": bool(ok_append)},
        "delete_particle": {"event": e3, "text": i3["text"]["raw"],
                            "grammar_after": i3["grammar"]["status"],
                            "ok": bool(ok_del1)},
        "delete_copula": {"event": e4, "text": i4["text"]["raw"],
                          "grammar_after": i4["grammar"]["status"],
                          "ok": bool(ok_del2)},
    }
    return ok, ev


def _check_counterfactual():
    g = LanguageInteractionField()
    for sid in ("box_top", "box_bottom", "box_left", "box_right"):
        g.step(("add_stroke", sid))
    cf1 = g.counterfactual(("add_stroke", "h1"), ("add_stroke", "v_in"))
    g_ok = (cf1["a"]["event"] == "glyph_formed:日"
            and cf1["b"]["event"] == "stroke_added"
            and cf1["a"]["feedback"]["glyph"]["formed"] == "日"
            and cf1["b"]["feedback"]["glyph"]["formed"] is None
            and cf1["events_differ"] and cf1["observations_differ"]
            and cf1["states_differ"] and cf1["restored_after"])

    f = _field_with_text("我是人")
    cf2 = f.counterfactual(("delete_char", 1), ("append_char", "吗"))
    a_g = cf2["a"]["feedback"]["grammar"]["status"]
    b_g = cf2["b"]["feedback"]["grammar"]["status"]
    t_ok = (cf2["a"]["event"] == "char_deleted"
            and cf2["b"]["event"] == "char_appended"
            and cf2["a"]["obs"]["text"] == "我人"
            and cf2["b"]["obs"]["text"] == "我是人吗"
            and a_g == "ungrammatical" and b_g == "sentence"
            and cf2["events_differ"] and cf2["observations_differ"]
            and cf2["states_differ"] and cf2["restored_after"])

    ev = {
        "glyph_from_口": {
            "action_a": cf1["a"]["action"], "event_a": cf1["a"]["event"],
            "formed_a": cf1["a"]["feedback"]["glyph"]["formed"],
            "action_b": cf1["b"]["action"], "event_b": cf1["b"]["event"],
            "formed_b": cf1["b"]["feedback"]["glyph"]["formed"],
            "events_differ": bool(cf1["events_differ"]),
            "observations_differ": bool(cf1["observations_differ"]),
            "states_differ": bool(cf1["states_differ"]),
            "restored_after": bool(cf1["restored_after"]),
            "ok": bool(g_ok),
        },
        "text_from_我是人": {
            "action_a": cf2["a"]["action"], "event_a": cf2["a"]["event"],
            "text_a": cf2["a"]["obs"]["text"], "grammar_a": a_g,
            "action_b": cf2["b"]["action"], "event_b": cf2["b"]["event"],
            "text_b": cf2["b"]["obs"]["text"], "grammar_b": b_g,
            "events_differ": bool(cf2["events_differ"]),
            "observations_differ": bool(cf2["observations_differ"]),
            "states_differ": bool(cf2["states_differ"]),
            "restored_after": bool(cf2["restored_after"]),
            "ok": bool(t_ok),
        },
    }
    return bool(g_ok and t_ok), ev


def _check_snapshot_restore():
    f = _field_with_text("我是人")
    for sid in ("box_top", "box_bottom", "box_left", "box_right", "h1"):
        f.step(("add_stroke", sid))
    f.step(("set_tone", 1, 2))
    snap = f.snapshot()
    obs_before = json.dumps(f.obs(), ensure_ascii=False, sort_keys=True)
    info_before = json.dumps(f.info(), ensure_ascii=False, sort_keys=True)

    f.step(("delete_char", 0))
    f.step(("remove_stroke", "box_top"))
    f.step(("append_char", "吗"))
    f.step(("set_tone", 0, 4))
    mutated = f.snapshot() != snap
    f.restore(snap)
    obs_after = json.dumps(f.obs(), ensure_ascii=False, sort_keys=True)
    info_after = json.dumps(f.info(), ensure_ascii=False, sort_keys=True)

    state_equal = f.snapshot() == snap
    exact = bool(state_equal and obs_before == obs_after
                 and info_before == info_after and mutated)
    ev = {
        "state_mutated_before_restore": bool(mutated),
        "state_equal_after_restore": bool(state_equal),
        "obs_equal_after_restore": bool(obs_before == obs_after),
        "info_equal_after_restore": bool(info_before == info_after),
        "restored_t": f.t,
        "state_keys": sorted(f.__dict__.keys()),
    }
    return exact, ev


def check():
    obs_ok, obs_ev = _check_observable()
    af_ok, af_ev = _check_action_feedback()
    glyph_ok, glyph_ev = _check_glyph_rule()
    grammar_ok, grammar_ev = _check_grammar()
    sandhi_ok, sandhi_ev = _check_phonology()
    phonotactics_ok, phonotactics_ev = _check_phonotactics()
    word_comp_ok, word_comp_ev = _check_word_composition()
    edit_ok, edit_ev = _check_sequence_edits()
    cf_ok, cf_ev = _check_counterfactual()
    sr_ok, sr_ev = _check_snapshot_restore()

    minimal_rules = {
        "glyph_stroke_composition": bool(glyph_ok),
        "tone_sandhi": bool(sandhi_ok),
        "syllable_phonotactics": bool(phonotactics_ok),
        "grammar_wellformedness": bool(grammar_ok),
        "word_composition": bool(word_comp_ok),
        "sequence_edit_feedback": bool(edit_ok),
    }
    checks = {
        "observable": bool(obs_ok),
        "action_feedback": bool(af_ok),
        "counterfactual_differs": bool(cf_ok),
        "snapshot_restore_exact": bool(sr_ok),
        "minimal_rule_checks": minimal_rules,
    }
    all_checks = bool(obs_ok and af_ok and cf_ok and sr_ok
                      and all(minimal_rules.values()))

    res = {
        "note": (
            "language interaction rule field v1: raw 9x9 glyph bitmap + raw "
            "character sequence + raw [initial, final, tone] triples; actions "
            "mutate language objects; feedback comes from glyph/word composition, "
            "tone sandhi, syllable phonotactics and a structural grammar; "
            "snapshot/restore and counterfactual replay. FIELD ONLY, deterministic, "
            "no training, no token statistics."
        ),
        "actions": list(LanguageInteractionField.actions),
        "action_signatures": [
            "add_stroke(stroke_id)", "remove_stroke(stroke_id)",
            "append_char(char)", "delete_char(index)", "swap_chars(i, j)",
            "compose(index)", "set_tone(index, tone)", "set_initial(index, initial)",
        ],
        "observation_schema": {
            "glyph_bitmap": "9x9 0/1 raster of current stroke set (raw)",
            "text": "raw character sequence string",
            "syllables": "raw [initial, final, tone] triple per character",
        },
        "rule_world": {
            "glyph_inventory": sorted(GLYPHS),
            "word_composition_rules": [
                "%s+%s->%s" % (a, b, c) for (a, b), c in COMPOSE.items()],
            "tone_sandhi_rules": [
                "一 before 4th -> 2", "一 before 1st/2nd/3rd -> 4",
                "一 before neutral -> 1", "一 final -> 1",
                "不 before 4th -> 2", "3rd + 3rd -> 2nd on first",
            ],
            "grammar": (
                "S -> NP PRED PART?; NP -> pron | n | adj n | num cl n; "
                "PRED -> cop NP | neg cop NP | vt NP | vi | neg vi | adj | neg adj"
            ),
            "syllable_rule": "Mandarin-ish (initial, final) legality table; tones 0..4",
        },
        "checks": checks,
        "all_checks": all_checks,
        "evidence": {
            "observable": obs_ev,
            "action_feedback_trace": af_ev,
            "glyph_stroke_composition": glyph_ev,
            "grammar_wellformedness": grammar_ev,
            "tone_sandhi": sandhi_ev,
            "syllable_phonotactics": phonotactics_ev,
            "word_composition": word_comp_ev,
            "sequence_edit_feedback": edit_ev,
            "counterfactual": cf_ev,
            "snapshot_restore": sr_ev,
        },
    }

    path = os.path.join(HERE, "language_interaction_field_v1_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    check()
