# -*- coding: utf-8 -*-
"""Programming interaction rule field v1 (相元可得性 conformance candidate).

Raw observation = editable source text + raw runtime state text
(`a = 3 ... --- pc=2; a=3; c=100`), no tokenization and no captions.
World = tiny deterministic interpreter over the raw source:
  assignment  `v = <int>`
  arithmetic  `v = <var> <+|-|*> <int>`
  branch      `if <var> <>|<|==> <int>`  (false -> skip next line)
  sequence    pc 0..n-1, then halted
Actions:
  ("set_variable", name, value)  edit the integer literal on `name = ...`
  ("change_operator", line, op)  edit the operator of arithmetic/if line
  ("branch", taken)              intervene at the current if-line
  ("step",)                      execute the next line from raw source
  ("reset",)                     pc=0, vars={}; source edits are kept
Events are emitted from actual execution / actual source state, not labels.
This is a field + interaction cross-section, NOT a trained model / NOT 相元.
"""
import copy
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM = (
    "a = 3\n"
    "c = 100\n"
    "b = a + 2\n"
    "if b > 4\n"
    "c = b * 2\n"
    "d = c - 3"
)
ARITH_OPS = ("+", "-", "*")
CMP_OPS = (">", "<", "==")
IDENT_RE = re.compile(r"[A-Za-z_]\w*")
INT_RE = re.compile(r"-?\d+")


class ProgrammingInteractionField:
    """minimal program-editing / execution world (deterministic, no model)."""

    actions = ("set_variable", "change_operator", "branch", "step", "reset")

    def __init__(self):
        self.source = PROGRAM      # raw editable source text
        self.pc = 0                # program counter
        self.vars = {}             # raw runtime variable store (name -> int)
        self.last_event = "reset"
        self.t = 0

    # ---- snapshot / restore --------------------------------------------------
    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    def restore(self, snap):
        self.__dict__.clear()
        self.__dict__.update(copy.deepcopy(snap))

    # ---- observable: raw source text + raw state text, no tokens/captions ----
    def state_text(self):
        parts = ["pc=%d" % self.pc]
        for name, value in self.vars.items():
            parts.append("%s=%d" % (name, value))
        return "; ".join(parts)

    def obs(self):
        return self.source + "\n---\n" + self.state_text()

    def info(self):
        return {
            "pc": self.pc,
            "vars": dict(self.vars),
            "line_count": len(self.source.split("\n")),
            "event": self.last_event,
            "t": self.t,
        }

    # ---- interpreter over raw source text ------------------------------------
    def _eval_rhs(self, toks):
        if len(toks) == 1 and INT_RE.fullmatch(toks[0]):
            return int(toks[0])
        if (len(toks) == 3 and IDENT_RE.fullmatch(toks[0])
                and toks[1] in ARITH_OPS and INT_RE.fullmatch(toks[2])):
            left = self.vars[toks[0]]          # KeyError -> undefined_var
            right = int(toks[2])
            if toks[1] == "+":
                return left + right
            if toks[1] == "-":
                return left - right
            return left * right
        raise ValueError("bad rhs")

    def _exec_next(self):
        lines = self.source.split("\n")
        if self.pc >= len(lines):
            return "halted"
        toks = lines[self.pc].split()
        if not toks:
            self.pc = min(self.pc + 1, len(lines))
            return "empty_line"
        if toks[0] == "if":
            if (len(toks) != 4 or toks[2] not in CMP_OPS
                    or not INT_RE.fullmatch(toks[3])):
                return "syntax_error"
            if toks[1] not in self.vars:
                return "undefined_var:" + toks[1]
            lhs, op, rhs = self.vars[toks[1]], toks[2], int(toks[3])
            cond = {">": lhs > rhs, "<": lhs < rhs, "==": lhs == rhs}[op]
            if cond:
                self.pc = min(self.pc + 1, len(lines))
                return "branch_true"
            self.pc = min(self.pc + 2, len(lines))
            return "branch_false"
        if len(toks) >= 3 and toks[1] == "=" and IDENT_RE.fullmatch(toks[0]):
            name, rhs_toks = toks[0], toks[2:]
            try:
                value = self._eval_rhs(rhs_toks)
            except KeyError as exc:
                return "undefined_var:" + str(exc.args[0])
            except ValueError:
                return "syntax_error"
            self.vars[name] = value
            self.pc = min(self.pc + 1, len(lines))
            return "assigned:%s=%d" % (name, value)
        return "syntax_error"

    # ---- source-editing / branch interventions -------------------------------
    def _set_variable(self, name, value):
        lines = self.source.split("\n")
        for i, line in enumerate(lines):
            toks = line.split()
            if len(toks) >= 2 and toks[0] == name and toks[1] == "=":
                new_toks = list(toks)
                lit_idx = None
                for j in range(len(new_toks) - 1, 1, -1):
                    if INT_RE.fullmatch(new_toks[j]):
                        lit_idx = j
                        break
                if lit_idx is None:
                    return "no_literal"
                new_toks[lit_idx] = str(value)
                new_line = " ".join(new_toks)
                if new_line == line:
                    return "unchanged"
                lines[i] = new_line
                self.source = "\n".join(lines)
                return "variable_set"
        return "no_target"

    def _change_operator(self, idx, op):
        lines = self.source.split("\n")
        if not (0 <= idx < len(lines)):
            return "bad_line"
        toks = lines[idx].split()
        if toks and toks[0] == "if":
            if len(toks) != 4:
                return "syntax_error"
            pos, allowed = 2, CMP_OPS
        elif len(toks) >= 5 and toks[1] == "=":
            pos, allowed = 3, ARITH_OPS
        elif len(toks) >= 3 and toks[1] == "=":
            return "no_operator"
        else:
            return "syntax_error"
        if op not in allowed:
            return "bad_operator"
        if toks[pos] == op:
            return "unchanged"
        toks[pos] = op
        lines[idx] = " ".join(toks)
        self.source = "\n".join(lines)
        return "operator_changed"

    def _branch(self, taken):
        lines = self.source.split("\n")
        if self.pc >= len(lines):
            return "not_at_branch"
        toks = lines[self.pc].split()
        if not toks or toks[0] != "if":
            return "not_at_branch"
        if (len(toks) != 4 or toks[2] not in CMP_OPS
                or not INT_RE.fullmatch(toks[3])):
            return "syntax_error"
        if taken:
            self.pc = min(self.pc + 1, len(lines))
            return "branch_forced_taken"
        self.pc = min(self.pc + 2, len(lines))
        return "branch_forced_skipped"

    # ---- action dispatch ------------------------------------------------------
    def step(self, action):
        if isinstance(action, str):
            kind, args = action, ()
        elif isinstance(action, (tuple, list)) and len(action) >= 1:
            kind, args = action[0], tuple(action[1:])
        else:
            raise ValueError("action must be a name or (name, *args)")
        if kind not in self.actions:
            raise ValueError("unknown action: %r" % (kind,))
        self.t += 1
        if kind == "step":
            if args:
                raise ValueError("step takes no arguments")
            event = self._exec_next()
        elif kind == "reset":
            if args:
                raise ValueError("reset takes no arguments")
            self.pc = 0
            self.vars = {}
            event = "reset"
        elif kind == "set_variable":
            if len(args) != 2:
                raise ValueError("set_variable(name, value)")
            event = self._set_variable(str(args[0]), int(args[1]))
        elif kind == "change_operator":
            if len(args) != 2:
                raise ValueError("change_operator(line, op)")
            event = self._change_operator(int(args[0]), str(args[1]))
        else:  # branch
            if len(args) != 1:
                raise ValueError("branch(taken)")
            event = self._branch(bool(args[0]))
        self.last_event = event
        return self.obs(), event, self.info()

    # ---- counterfactual replay ------------------------------------------------
    def counterfactual(self, action_a, action_b):
        snap = self.snapshot()
        oa, ea, ia = self.step(action_a)
        self.restore(snap)
        ob, eb, ib = self.step(action_b)
        self.restore(snap)
        return {
            "a": {"event": ea, "obs": oa, "info": ia},
            "b": {"event": eb, "obs": ob, "info": ib},
        }


def _run(field, max_steps=16):
    trace = []
    for _ in range(max_steps):
        obs, event, _ = field.step("step")
        trace.append((event, obs))
        if event == "halted":
            break
    return trace


def check():
    # ---------------- 1. observable: raw source text + raw state text --------
    f = ProgrammingInteractionField()
    o0 = f.obs()
    raw_obs = bool(
        isinstance(o0, str)
        and o0 == PROGRAM + "\n---\n" + f.state_text()
        and o0.startswith(
            "a = 3\nc = 100\nb = a + 2\nif b > 4\nc = b * 2\nd = c - 3\n---\n")
        and "pc=0" in o0
    )
    o1, e1, _ = f.step("step")
    o2, e2, _ = f.step("step")
    state_obs = bool(
        e1 == "assigned:a=3" and e2 == "assigned:c=100"
        and o1 != o0 and o2 != o1
        and "a=3" in o1 and "pc=1" in o1
        and "c=100" in o2 and "pc=2" in o2 and "a=3" in o2
    )
    g_obs = ProgrammingInteractionField()
    g_obs.step(("set_variable", "a", 5))
    edited_obs = ("a = 5" in g_obs.obs() and "pc=0" in g_obs.obs())
    observable = bool(raw_obs and state_obs and edited_obs)

    # ---------------- 2. action_feedback: events from real source/exec -------
    h = ProgrammingInteractionField()
    _, e_step, i_step = h.step("step")
    step_fb = (e_step == "assigned:a=3" and i_step["vars"] == {"a": 3}
               and i_step["pc"] == 1)
    _, e_set, _ = h.step(("set_variable", "a", 5))
    set_fb = (e_set == "variable_set"
              and h.source.split("\n")[0] == "a = 5"
              and "a = 5" in h.obs())
    _, e_op, _ = h.step(("change_operator", 2, "*"))
    op_fb = (e_op == "operator_changed"
             and h.source.split("\n")[2] == "b = a * 2")
    _, e_bad, _ = h.step(("change_operator", 0, "+"))
    bad_fb = (e_bad == "no_operator"
              and h.source.split("\n")[0] == "a = 5")
    _, e_nb, _ = h.step(("branch", False))
    nb_fb = (e_nb == "not_at_branch" and h.pc == 1)
    _, e_rst, _ = h.step("reset")
    reset_fb = (e_rst == "reset" and h.pc == 0 and h.vars == {}
                and h.source.split("\n")[2] == "b = a * 2")
    action_feedback = bool(step_fb and set_fb and op_fb and bad_fb
                           and nb_fb and reset_fb)

    # ---------------- 3. minimal rule checks ---------------------------------
    # (a) assignment: literal edit changes what the interpreter actually assigns
    fa = ProgrammingInteractionField()
    _, ea0, ia0 = fa.step("step")
    _, e_sa, _ = fa.step(("set_variable", "a", 5))
    src_a = fa.source
    fa.step("reset")
    oa1, ea1, ia1 = fa.step("step")
    assignment = bool(
        ea0 == "assigned:a=3" and ia0["vars"] == {"a": 3}
        and e_sa == "variable_set" and "a = 5" in src_a
        and ea1 == "assigned:a=5" and ia1["vars"]["a"] == 5
        and "a=5" in oa1
    )

    # (b) arithmetic: operator edit changes the computed value (+,-,*)
    def b_for(op):
        fb = ProgrammingInteractionField()
        if op is not None:
            fb.step(("change_operator", 2, op))
        fb.step("step")
        fb.step("step")
        _, ev, info = fb.step("step")
        return info["vars"].get("b"), ev

    b_add, ev_add = b_for(None)   # 3 + 2
    b_mul, ev_mul = b_for("*")    # 3 * 2
    b_sub, ev_sub = b_for("-")    # 3 - 2
    arithmetic = bool(
        (b_add, b_mul, b_sub) == (5, 6, 1)
        and ev_add == "assigned:b=5"
        and ev_mul == "assigned:b=6"
        and ev_sub == "assigned:b=1"
    )

    # (c) branch: real condition evaluation + agent branch intervention
    fc = ProgrammingInteractionField()
    trace_c = _run(fc)
    ev_c = [e for e, _ in trace_c]
    vars_c = dict(fc.vars)
    default_branch = bool(
        ev_c == ["assigned:a=3", "assigned:c=100", "assigned:b=5",
                 "branch_true", "assigned:c=10", "assigned:d=7", "halted"]
        and vars_c == {"a": 3, "c": 10, "b": 5, "d": 7}
    )

    fd = ProgrammingInteractionField()
    fd.step(("set_variable", "a", 0))
    ev_d = [e for e, _ in _run(fd)]
    vars_d = dict(fd.vars)
    false_branch = bool(
        ev_d == ["assigned:a=0", "assigned:c=100", "assigned:b=2",
                 "branch_false", "assigned:d=97", "halted"]
        and vars_d == {"a": 0, "c": 100, "b": 2, "d": 97}
    )

    fe = ProgrammingInteractionField()
    fe.step(("change_operator", 3, "<"))
    ev_e = [e for e, _ in _run(fe)]
    vars_e = dict(fe.vars)
    flipped_branch = bool(
        "branch_false" in ev_e and "branch_true" not in ev_e
        and vars_e == {"a": 3, "c": 100, "b": 5, "d": 97}
    )

    ff = ProgrammingInteractionField()
    ff.step("step"); ff.step("step"); ff.step("step")   # pc=3, at `if b > 4`
    snap_b = ff.snapshot()
    _, e_take, i_take = ff.step(("branch", True))
    _, e_take2, _ = ff.step("step")                    # c = b * 2 -> 10
    _, e_take3, _ = ff.step("step")                    # d = c - 3 -> 7
    vars_take = dict(ff.vars)
    ff.restore(snap_b)
    _, e_skip, i_skip = ff.step(("branch", False))
    _, e_skip2, _ = ff.step("step")                    # d = c - 3 -> 97
    vars_skip = dict(ff.vars)
    forced_branch = bool(
        e_take == "branch_forced_taken" and i_take["pc"] == 4
        and e_take2 == "assigned:c=10" and e_take3 == "assigned:d=7"
        and vars_take == {"a": 3, "c": 10, "b": 5, "d": 7}
        and e_skip == "branch_forced_skipped" and i_skip["pc"] == 5
        and e_skip2 == "assigned:d=97"
        and vars_skip == {"a": 3, "c": 100, "b": 5, "d": 97}
    )
    branch = bool(default_branch and false_branch and flipped_branch
                  and forced_branch)

    # (d) sequence: ordered execution; reset replays the exact same trace
    fg = ProgrammingInteractionField()
    trace1 = _run(fg)
    vars_seq1 = dict(fg.vars)
    obs_seq1 = fg.obs()
    fg.step("reset")
    trace2 = _run(fg)
    sequence = bool(trace1 == trace2 and len(trace1) == 7
                    and fg.vars == vars_seq1 and fg.obs() == obs_seq1)

    # ---------------- 4. counterfactual replay -------------------------------
    fh = ProgrammingInteractionField()
    fh.step("step"); fh.step("step"); fh.step("step")  # pc=3, a=3,c=100,b=5
    snap_cf = fh.snapshot()
    obs_cf0 = fh.obs()
    cf = fh.counterfactual("step", ("branch", False))
    ea, eb = cf["a"]["event"], cf["b"]["event"]
    oa, ob = cf["a"]["obs"], cf["b"]["obs"]
    ia, ib = cf["a"]["info"], cf["b"]["info"]
    cf_restore_1 = (fh.snapshot() == snap_cf and fh.obs() == obs_cf0)
    cf1 = bool(ea == "branch_true" and eb == "branch_forced_skipped"
               and ia["pc"] == 4 and ib["pc"] == 5 and oa != ob)

    fi = ProgrammingInteractionField()
    snap_i = fi.snapshot()
    obs_i = fi.obs()
    fi.step(("change_operator", 2, "*"))
    fi.step("step"); fi.step("step"); fi.step("step")
    b_cf_mul, obs_cf_mul = fi.vars.get("b"), fi.obs()
    fi.restore(snap_i)
    fi.step(("change_operator", 2, "-"))
    fi.step("step"); fi.step("step"); fi.step("step")
    b_cf_sub, obs_cf_sub = fi.vars.get("b"), fi.obs()
    fi.restore(snap_i)
    cf_restore_2 = (fi.snapshot() == snap_i and fi.obs() == obs_i)
    cf2 = bool(b_cf_mul == 6 and b_cf_sub == 1 and obs_cf_mul != obs_cf_sub)
    counterfactual_differs = bool(cf1 and cf2 and cf_restore_1 and cf_restore_2)

    # ---------------- 5. snapshot / restore exactness ------------------------
    fj = ProgrammingInteractionField()
    fj.step("step"); fj.step("step")   # pc=2, a=3, c=100
    snap_j = fj.snapshot()
    obs_j = fj.obs()
    src_j = fj.source

    def mutate(field):
        field.step(("change_operator", 2, "*"))
        field.step("step")              # b = 6, pc=3
        field.step(("branch", True))    # pc=4
        field.step("step")              # c = 12, pc=5
        return field.snapshot(), field.obs()

    mutated_snap, mutated_obs = mutate(fj)
    fj.restore(snap_j)
    restored_exact = (fj.snapshot() == snap_j and fj.obs() == obs_j
                      and fj.source == src_j)
    fj.restore(snap_j)
    replay1 = mutate(fj)
    fj.restore(snap_j)
    replay2 = mutate(fj)
    deterministic = bool(replay1 == replay2 and replay1[0] == mutated_snap
                         and replay1[1] == mutated_obs)
    snapshot_restore_exact = bool(restored_exact and deterministic)

    # ---------------- result --------------------------------------------------
    checks = {
        "assignment": bool(assignment),
        "arithmetic": bool(arithmetic),
        "branch": bool(branch),
        "sequence": bool(sequence),
    }
    all_checks = bool(observable and action_feedback and counterfactual_differs
                      and snapshot_restore_exact and all(checks.values()))
    res = {
        "note": ("programming interaction field v1: raw source text + raw state "
                 "observation, tiny deterministic interpreter, actions "
                 "(set_variable/change_operator/branch/step/reset), world feedback "
                 "from real execution/source state, snapshot/restore, "
                 "counterfactual replay; FIELD ONLY, not trained/相元"),
        "program_source": PROGRAM,
        "actions": list(ProgrammingInteractionField.actions),
        "observable": bool(observable),
        "action_feedback": bool(action_feedback),
        "counterfactual_differs": bool(counterfactual_differs),
        "snapshot_restore_exact": bool(snapshot_restore_exact),
        "checks": checks,
        "evidence": {
            "default_trace_events": ev_c,
            "default_final_vars": vars_c,
            "assignment_set_a5_result": {"event": ea1, "a": ia1["vars"].get("a")},
            "arithmetic_b": {"+": b_add, "*": b_mul, "-": b_sub},
            "branch_false_via_a0": {"events": ev_d, "vars": vars_d},
            "branch_flipped_if_lt": {"events": ev_e, "vars": vars_e},
            "branch_forced_taken_vars": vars_take,
            "branch_forced_skipped_vars": vars_skip,
            "counterfactual_step_vs_branch": {
                "a": {"event": ea, "pc": ia["pc"]},
                "b": {"event": eb, "pc": ib["pc"]},
                "obs_differ": bool(oa != ob),
            },
            "counterfactual_op_mul_vs_sub": {"b_mul": b_cf_mul, "b_sub": b_cf_sub},
            "snapshot_restore": bool(snapshot_restore_exact),
        },
        "all_checks": all_checks,
    }
    out_path = os.path.join(HERE, "programming_interaction_field_v1_results.json")
    with open(out_path, "w", encoding="utf-8") as fh_out:
        json.dump(res, fh_out, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    check()
