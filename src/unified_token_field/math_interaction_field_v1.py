# -*- coding: utf-8 -*-
"""Math/logic interaction rule field v1 (相元可得性 first conformance candidate).

Raw symbolic observation: a sequence of native math glyphs
(digits, '+', '−', '×', '(', ')', '=', '?') — no English caption, no vocab IDs.
The agent acts:
  ("set_operand", i, v)   i in {0,1,2}, v in 0..9
  ("set_operator", j, op) j in {0,1}, op in {'+','−','×'}
  ("apply",)              world computes the value; result glyphs appear
  ("undo",)               revert the last non-undo action
  ("toggle_carry",)       world rule: ordinary integer arithmetic <-> mod-10
  ("toggle_assoc",)       world rule: left grouping <-> right grouping
Feedback is the arithmetic consequence itself (apply -> result), not a label
table. snapshot/restore and counterfactual replay are exact.
This is a FIELD + INTERACTION cross-section, NOT a trained rule model:
no training, no learned parameters, no labels-only dataset.
"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GLYPHS = frozenset("0123456789+−×()=?")
OPS = ("+", "−", "×")


class MathLogicField:
    """Three operands, two operators, a carry rule and a grouping rule."""

    actions = ("set_operand", "set_operator", "apply", "undo",
               "toggle_carry", "toggle_assoc")

    def __init__(self):
        self.operands = [2, 3, 0]
        self.operators = ["+", "+"]
        self.carry = True    # True: integer arithmetic; False: digit arithmetic mod 10
        self.assoc = "left"  # "left": ((a o1 b) o2 c); "right": (a o1 (b o2 c))
        self.result = None
        self.last_event = "reset"
        self.t = 0
        self.undo_stack = []

    # ---------- state / replay ----------
    def _core(self):
        return {"operands": list(self.operands), "operators": list(self.operators),
                "carry": self.carry, "assoc": self.assoc, "result": self.result}

    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    def restore(self, snap):
        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(snap))

    # ---------- observation ----------
    def _result_tokens(self, value):
        if not self.carry:
            return [str(value % 10)]
        return ["−" if ch == "-" else ch for ch in str(value)]

    def obs(self):
        a, b, c = (str(v) for v in self.operands)
        o1, o2 = self.operators
        res = ["?"] if self.result is None else self._result_tokens(self.result)
        if self.assoc == "left":
            return ("(", a, o1, b, ")", o2, c, "=", *res)
        return (a, o1, "(", b, o2, c, ")", "=", *res)

    def info(self):
        return {"operands": list(self.operands), "operators": list(self.operators),
                "carry": self.carry, "assoc": self.assoc,
                "result": self.result,
                "result_symbol": (None if self.result is None
                                  else "".join(self._result_tokens(self.result))),
                "expression": "".join(self.obs()),
                "event": self.last_event, "t": self.t,
                "undo_depth": len(self.undo_stack)}

    # ---------- world rule ----------
    def _bin(self, x, op, y):
        if op == "+":
            r = x + y
        elif op == "−":
            r = x - y
        elif op == "×":
            r = x * y
        else:
            raise ValueError("operator must be one of %r" % (OPS,))
        return r if self.carry else r % 10

    def _eval(self):
        a, b, c = self.operands
        o1, o2 = self.operators
        if self.assoc == "left":
            return self._bin(self._bin(a, o1, b), o2, c)
        return self._bin(a, o1, self._bin(b, o2, c))

    # ---------- interaction ----------
    def step(self, action):
        if isinstance(action, str):
            action = (action,)
        if not isinstance(action, (tuple, list)) or not action:
            raise ValueError("bad action")
        name, args = action[0], list(action[1:])
        if name not in self.actions:
            raise ValueError("unknown action: %r" % (name,))
        self.t += 1
        if name != "undo":
            self.undo_stack.append(self._core())
            self.result = None  # any new action invalidates the displayed value
        if name == "set_operand":
            i, v = args
            if i not in (0, 1, 2) or not isinstance(v, int) or not 0 <= v <= 9:
                raise ValueError("set_operand(i in 0..2, v in 0..9)")
            if self.operands[i] == v:
                event = "no_change"
            else:
                self.operands[i] = v
                event = "operand_set"
        elif name == "set_operator":
            j, op = args
            if j not in (0, 1) or op not in OPS:
                raise ValueError("set_operator(j in 0..1, op in %r)" % (OPS,))
            if self.operators[j] == op:
                event = "no_change"
            else:
                self.operators[j] = op
                event = "operator_set"
        elif name == "apply":
            if args:
                raise ValueError("apply takes no args")
            self.result = self._eval()
            event = "applied"
        elif name == "toggle_carry":
            if args:
                raise ValueError("toggle_carry takes no args")
            self.carry = not self.carry
            event = "carry_on" if self.carry else "carry_off"
        elif name == "toggle_assoc":
            if args:
                raise ValueError("toggle_assoc takes no args")
            self.assoc = "right" if self.assoc == "left" else "left"
            event = "assoc_right" if self.assoc == "right" else "assoc_left"
        else:  # undo
            if args:
                raise ValueError("undo takes no args")
            if self.undo_stack:
                core = self.undo_stack.pop()
                self.operands = core["operands"]
                self.operators = core["operators"]
                self.carry = core["carry"]
                self.assoc = core["assoc"]
                self.result = core["result"]
                event = "undone"
            else:
                event = "nothing_to_undo"
        self.last_event = event
        return self.obs(), event, self.info()

    def set_operand(self, i, v):
        return self.step(("set_operand", i, v))

    def set_operator(self, j, op):
        return self.step(("set_operator", j, op))

    def apply(self):
        return self.step(("apply",))

    def undo(self):
        return self.step(("undo",))

    def toggle_carry(self):
        return self.step(("toggle_carry",))

    def toggle_assoc(self):
        return self.step(("toggle_assoc",))

    def counterfactual(self, branch_a, branch_b):
        """Replay two action branches from the same snapshot, then restore."""
        snap = self.snapshot()
        out = {}
        for key, branch in (("a", branch_a), ("b", branch_b)):
            self.restore(snap)
            trace = []
            for action in branch:
                obs, event, info = self.step(action)
                trace.append({"obs": list(obs), "event": event,
                              "result": info["result"]})
            out[key] = trace
        self.restore(snap)
        return out


def _make(operands=(2, 3, 0), operators=("+", "+"), carry=True, assoc="left"):
    """Configure a fresh field through the public actions only."""
    f = MathLogicField()
    for i, v in enumerate(operands):
        f.set_operand(i, v)
    for j, op in enumerate(operators):
        f.set_operator(j, op)
    if f.carry != carry:
        f.toggle_carry()
    if f.assoc != assoc:
        f.toggle_assoc()
    return f


def _result(operands, operators, carry=True, assoc="left"):
    return _make(operands, operators, carry, assoc).apply()[2]["result"]


def check():
    checks = {}

    # 1) raw native-symbol observation: single glyphs, no caption words/IDs
    f = _make((7, 5, 0), ("+", "+"))
    pre = f.obs()
    obs, ev, inf = f.apply()
    exp_pre = ("(", "7", "+", "5", ")", "+", "0", "=", "?")
    exp_post = ("(", "7", "+", "5", ")", "+", "0", "=", "1", "2")
    checks["raw_symbol_observation"] = bool(
        pre == exp_pre and obs == exp_post and ev == "applied"
        and all(s in GLYPHS for s in obs)
        and all(isinstance(s, str) and len(s) == 1 for s in obs))

    # 2) set_operand / set_operator change the observable expression
    f = _make((7, 5, 0), ("+", "+"))
    o1, e1, _ = f.set_operand(0, 3)
    o2, e2, _ = f.set_operator(1, "×")
    _, e3, _ = f.set_operand(0, 3)
    _, e4, _ = f.set_operator(1, "×")
    checks["operand_operator_actions"] = bool(
        e1 == "operand_set" and o1[1] == "3"
        and e2 == "operator_set" and o2[5] == "×"
        and e3 == "no_change" and e4 == "no_change")

    # 3) apply feedback is deterministic arithmetic; repeated apply identical
    f = _make((3, 4, 0), ("+", "+"))
    a1, ea, ia = f.apply()
    a2, eb, ib = f.apply()
    checks["apply_feedback_deterministic"] = bool(
        a1 == a2 and ea == eb == "applied"
        and ia["result"] == ib["result"] == 7)

    # 4) carry toggle switches the world rule (12 -> 2 for 7+5)
    carry_ok = True
    for a, b in ((7, 5), (8, 6), (9, 9), (2, 9)):
        g = _make((a, b, 0), ("+", "+"), carry=True)
        _, _, ion = g.apply()
        _, et, _ = g.toggle_carry()
        _, _, ioff = g.apply()
        carry_ok = carry_ok and (ion["result"] == a + b
                                 and ioff["result"] == (a + b) % 10
                                 and et == "carry_off")
    checks["carry_toggle_changes_rule"] = bool(carry_ok)

    # 5) associativity toggle: grouping is observable; subtraction changes,
    #    addition and multiplication stay invariant
    sub_l = _result((9, 4, 2), ("−", "−"), assoc="left")    # 3
    sub_r = _result((9, 4, 2), ("−", "−"), assoc="right")   # 7
    add_l = _result((9, 4, 2), ("+", "+"), assoc="left")
    add_r = _result((9, 4, 2), ("+", "+"), assoc="right")
    mul_l = _result((2, 3, 4), ("×", "×"), assoc="left")
    mul_r = _result((2, 3, 4), ("×", "×"), assoc="right")
    g = _make((9, 4, 2), ("−", "−"), assoc="left")
    left_obs = g.obs()
    right_obs = g.toggle_assoc()[0]
    checks["assoc_toggle_rule"] = bool(
        (sub_l, sub_r) == (3, 7) and add_l == add_r == 15
        and mul_l == mul_r == 24
        and left_obs[:2] == ("(", "9") and right_obs[:3] == ("9", "−", "("))

    # 6) undo reverts the last action (and only the last action)
    g = _make((6, 2, 0), ("+", "+"))
    o0 = g.obs()
    g.apply()                 # -> 8
    g.set_operand(0, 1)       # -> (1+2)+0=?
    u1, eu1, _ = g.undo()     # set_operand undone
    u2, eu2, iu2 = g.undo()   # apply undone
    checks["undo_restores"] = bool(
        eu1 == eu2 == "undone" and u1[-1] == "8" and u1[1] == "6"
        and u2 == o0 and iu2["result"] is None)

    # 7) snapshot/restore exact + deterministic replay of the same trace
    g = _make((8, 3, 1), ("×", "−"), carry=True, assoc="right")
    snap = g.snapshot()
    snap_obs = g.obs()
    snap_info = g.info()
    trace = [("apply",), ("toggle_carry",), ("set_operand", 1, 9),
             ("apply",), ("undo",), ("toggle_assoc",), ("apply",)]
    g.restore(snap)
    exact_before = (g.snapshot() == snap and g.obs() == snap_obs
                    and g.info() == snap_info)
    run1 = []
    for act in trace:
        o, e, i = g.step(act)
        run1.append((o, e, i))
    g.restore(snap)
    exact_after = (g.snapshot() == snap and g.obs() == snap_obs
                   and g.info() == snap_info)
    run2 = []
    for act in trace:
        o, e, i = g.step(act)
        run2.append((o, e, i))
    g.restore(snap)
    checks["snapshot_restore_exact"] = bool(exact_before and exact_after)
    checks["replay_deterministic"] = bool(run1 == run2)

    # 8) counterfactual replay from one state (same start, two futures)
    g = _make((7, 5, 0), ("+", "+"))
    before_obs, before_t = g.obs(), g.t
    cf = g.counterfactual([("apply",)], [("toggle_carry",), ("apply",)])
    checks["counterfactual_replay"] = bool(
        cf["a"][-1]["result"] == 12 and cf["b"][-1]["result"] == 2
        and cf["a"][-1]["obs"] != cf["b"][-1]["obs"]
        and g.obs() == before_obs and g.t == before_t and g.result is None)

    # 9) minimal rule core: commutativity (both regimes, train + held-out pairs)
    disc = [(0, 1), (1, 2), (2, 3), (3, 4)]
    hold = [(4, 9), (6, 5), (7, 8), (8, 9)]
    comm = all(
        _result((a, b, 0), ("+", "+"), carry=c)
        == _result((b, a, 0), ("+", "+"), carry=c)
        for a, b in disc + hold for c in (True, False))
    checks["commutative_addition"] = bool(comm)

    # 10) identities: a + 0 = a, a * 1 = a
    ident_add = all(_result((a, 0, 0), ("+", "+"), carry=c) == a
                    and _result((0, a, 0), ("+", "+"), carry=c) == a
                    for a in range(10) for c in (True, False))
    ident_mul = all(_result((a, 1, 1), ("×", "×"), carry=c) == a
                    for a in range(10) for c in (True, False))
    checks["identity_addition_zero"] = bool(ident_add)
    checks["identity_multiplication_one"] = bool(ident_mul)

    # 11) inverse: a − a = 0
    inv = all(_result((a, a, 0), ("−", "+"), carry=c) == 0
              for a in range(10) for c in (True, False))
    checks["inverse_subtraction_zero"] = bool(inv)

    # 12) operator change alters both the glyph and the computed value
    g = _make((3, 4, 0), ("+", "+"))
    o1, _, i1 = g.apply()             # 7
    _, e2, _ = g.set_operator(0, "×")
    o2, _, i2 = g.apply()             # 12
    _, e3, _ = g.set_operator(0, "−")
    o3, _, i3 = g.apply()             # −1
    checks["operator_change"] = bool(
        i1["result"] == 7 and i2["result"] == 12 and i3["result"] == -1
        and e2 == "operator_set" and e3 == "operator_set"
        and o1[2] == "+" and o2[2] == "×" and o3[2] == "−"
        and o3[-2:] == ("−", "1"))

    # 13) hold-out consistency: rules seen on discovery pairs hold on unseen
    #     carry-producing pairs; independent arithmetic oracle (not labels)
    hold_ok = all(
        _result((a, b, 0), ("+", "+")) == a + b
        and _result((b, a, 0), ("+", "+")) == a + b
        and _result((a, a, 0), ("−", "+")) == 0
        and _result((a, b, 0), ("+", "+"), carry=False) == (a + b) % 10
        for a, b in hold)
    checks["holdout_consistency"] = bool(hold_ok)

    # short native-symbol demo trace
    d = _make((7, 5, 0), ("+", "+"))
    demo = {"start_obs": "".join(d.obs())}
    o, e, i = d.apply()
    demo["apply"] = {"obs": "".join(o), "event": e, "result": i["result"]}
    o, e, i = d.toggle_carry()
    demo["toggle_carry"] = {"obs": "".join(o), "event": e}
    o, e, i = d.apply()
    demo["apply_no_carry"] = {"obs": "".join(o), "event": e, "result": i["result"]}
    o, e, i = d.set_operator(0, "×")
    demo["set_operator_mul"] = {"obs": "".join(o), "event": e}
    o, e, i = d.apply()
    demo["apply_mul_no_carry"] = {"obs": "".join(o), "event": e, "result": i["result"]}
    o, e, i = d.toggle_assoc()
    demo["toggle_assoc"] = {"obs": "".join(o), "event": e}
    o, e, i = d.undo()
    demo["undo"] = {"obs": "".join(o), "event": e, "result": i["result"]}

    gates = {
        "observable_raw_symbols": checks["raw_symbol_observation"],
        "touchable_actions": bool(checks["operand_operator_actions"]
                                  and checks["apply_feedback_deterministic"]),
        "feedback_from_world_not_label_table": bool(
            checks["apply_feedback_deterministic"]
            and checks["carry_toggle_changes_rule"]),
        "counterfactual_replay": bool(checks["counterfactual_replay"]
                                      and checks["snapshot_restore_exact"]
                                      and checks["replay_deterministic"]),
        "minimal_rule_core": bool(
            checks["commutative_addition"] and checks["identity_addition_zero"]
            and checks["identity_multiplication_one"]
            and checks["inverse_subtraction_zero"] and checks["operator_change"]
            and checks["assoc_toggle_rule"]),
        "agent_relative_observation": bool(
            checks["operand_operator_actions"] and checks["assoc_toggle_rule"]
            and checks["operator_change"]),
        "holdout": checks["holdout_consistency"],
    }
    res = {
        "note": ("math/logic interaction rule field v1: raw native-symbol "
                 "observation, agent actions, deterministic arithmetic feedback, "
                 "snapshot/restore, counterfactual replay, minimal rule-core "
                 "checks; FIELD ONLY, not trained/相元, no labels-only"),
        "actions": list(MathLogicField.actions),
        "operators": list(OPS),
        "xiangyuan_gates": gates,
        "demo": demo,
        "checks": checks,
        "all_checks": bool(all(checks.values()) and all(gates.values())),
    }
    out_path = os.path.join(HERE, "math_interaction_field_v1_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    try:  # Windows console may default to GBK; native glyphs include '−' and '×'
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    check()
