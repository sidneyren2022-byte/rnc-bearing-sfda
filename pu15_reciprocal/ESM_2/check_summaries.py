"""Consistency checks for Online Resource 2, Python 3.8+.

Only the files beside this script are used. No model, raw signal or external
package is needed. AUCs and resolved vote ties are supplied as panel data.
"""
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
from math import isclose
from pathlib import Path
from statistics import fmean, quantiles, median


HERE = Path(__file__).resolve().parent
TOL = 1e-8
METRICS = ("macro_f1", "false_alarm", "detection", "binary_ba", "correct_ring",
           "wrong_ring", "detection_auc", "margin_auc", "ring_auc")
ROLES = ("seen", "unseen")
VOTE_NAMES = ("healthy_vote", "outer_vote", "inner_vote")
# Coefficients of the four input settings, then the learning and BN controls.
TERMS = {
    "mask": {"A10": .5, "A00": -.5, "A11": .5, "A01": -.5},
    "noise": {"A01": .5, "A00": -.5, "A11": .5, "A10": -.5},
    "joint": {"A11": 1, "A00": -1},
    "mask_without_noise": {"A10": 1, "A00": -1},
    "mask_with_noise": {"A11": 1, "A01": -1},
    "mask_by_noise": {"A11": 1, "A01": -1, "A10": -1, "A00": 1},
    "KL": {"A11": .5, "N+S": -.5, "RNC": .5, "BN_only": -.5},
    "BN": {"BN_only": .5, "N+S": -.5, "RNC": .5, "A11": -.5},
    "KL_by_BN": {"RNC": 1, "A11": -1, "BN_only": -1, "N+S": 1},
    "BN_without_KL": {"BN_only": 1, "N+S": -1},
    "BN_with_KL": {"RNC": 1, "A11": -1},
    "before_cal": {"RNC": 1, "N+S": -1},
    "after_cal": {"RNC_cal": 1, "N+S_cal": -1},
    "change_cal": {"RNC_cal": 1, "N+S_cal": -1, "RNC": -1, "N+S": 1},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_integrity():
    lines = (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    checked = set()
    for line in lines:
        digest, name = line.split("  ", 1)
        require(Path(name).name == name and name not in checked, "Invalid checksum entry")
        file = HERE / name
        require(not file.is_symlink() and sha256(file.read_bytes()).hexdigest() == digest,
                "Checksum mismatch for " + name)
        checked.add(name)
    require(len(checked)==33 and "README.md" in checked and "check_summaries.py" in checked,
            "Expected checksums for 31 CSVs, README and script")
    require({p.name for p in HERE.glob("*.csv")} == checked-{"README.md","check_summaries.py"},
            "CSV files do not match manifest")


def rows(name):
    with (HERE / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
        yield from DictReader(stream)


def mean(vectors):
    return tuple(fmean(column) for column in zip(*vectors))


def verify(row, calculated):
    for field, value in calculated.items():
        require(isclose(float(row[field]), value, abs_tol=TOL, rel_tol=0),
                f"Mismatch in {field}, calculated {value} versus {row}")


def verify_vector(row, values, suffix=""):
    verify(row, {name + suffix: v for name, v in zip(METRICS, values)})


def panel(r):
    return (int(r["pair"]), r["source"], r["target"], int(r["seed"]), r["test_group"])


def identity(r):
    return panel(r), r["role"], r["method"]


def print_values(label, values):
    print(f"{label:19}", " ".join(f"{round(v, 10):8.2f}" if isinstance(v, float)
                                  else f"{v:>8}" for v in values))


def read_panels():
    pairs = {int(r["pair"]): (r["group_1"], r["group_2"]) for r in rows("01_pairs")}
    members = {r["group"]: (r["healthy"], r["outer_ring"], r["inner_ring"])
               for r in rows("02_groups")}
    methods = {r["method"] for r in rows("03_configurations")}
    scores, votes, sizes, counts = {}, {}, {}, defaultdict(dict)
    for r in rows("04_panel_scores"):
        k = identity(r)
        p, role, method = k
        require(k not in scores and method in methods and p[4] in pairs[p[0]], str(k))
        expected = {"seen": p[4], "unseen": next(g for g in pairs[p[0]] if g != p[4]),
                    "base": "none"}[role]
        require(r["adapt_group"] == expected and (method == "Source") == (role == "base"), str(k))
        scores[k] = tuple(float(r[x]) for x in METRICS)
        votes[k] = tuple(int(r[x]) for x in VOTE_NAMES)
        sizes[k] = int(r["n_windows"])
    ties = 0
    for r in rows("05_bearing_votes"):
        k = identity(r)
        t = int(r["truth"])
        c = tuple(int(r[x]) for x in ("votes_healthy", "votes_outer", "votes_inner"))
        require(t not in counts[k] and members[k[0][4]][t] == r["bearing"], str(k))
        require(sum(c) == int(r["n_windows"]) and min(c) >= 0, str(k))
        require(int(r["vote"]) == votes[k][t] and c[votes[k][t]] == max(c), str(k))
        tied = c.count(max(c)) > 1
        require(int(r["vote_tie"]) == tied, str(k))
        ties += tied
        counts[k][t] = c
    require(len(scores) == len(counts) == 7920 and ties == 37, "Incomplete panels")
    # Cross-check all six non-ranking scores from the confusion counts.
    for k, value in scores.items():
        m = [counts[k][i] for i in range(3)]
        require(sum(map(sum, m)) == sizes[k], str(k))
        a = [[n / sum(row) for n in row] for row in m]
        f = 200 * fmean(a[i][i] / (1 + sum(row[i] for row in a)) for i in range(3))
        fa = 100 * (1 - a[0][0])
        det = 100 - 50 * (a[1][0] + a[2][0])
        correct = 50 * (a[1][1] + a[2][2])
        rebuilt = (f, fa, det, (100 - fa + det) / 2, correct, det - correct)
        require(max(abs(x-y) for x, y in zip(value, rebuilt)) < TOL, str(k))
    require(sum(sizes.values()) == 2843280, "Unexpected number of scored windows")
    print(f"Verified {len(scores)} panels, {3*len(counts)} votes, {ties} count ties.")
    return pairs, members, scores, votes, counts


def table2(scores):
    accum = defaultdict(list)
    for (_, role, method), vec in scores.items():
        accum[method, role].append(vec)
    require(all(len(seq) == 240 for seq in accum.values()), "Expected 240 panels per role")
    means = {k: mean(v) for k, v in accum.items()}
    for role in ROLES:
        means["Random_mean", role] = mean([means[f"Random_{i}", role] for i in range(1, 6)])
    for r in rows("06_method_means"):
        verify_vector(r, means[r["method"], r["role"]])
    print("\nTable 2 (%)")
    print_values("Method", ("F1 seen", "FA seen", "F1 held", "FA held", "Detect.", "BA"))
    for m in ("Source", "AdaBN", "AaD", "Random_mean", "N+S", "BN_only",
              "A00", "A10", "A01", "A11", "RNC", "N+S_cal", "RNC_cal"):
        seen = ("-", "-") if m == "Source" else means[m, "seen"][:2]
        other = means[m, "base" if m == "Source" else "unseen"][:4]
        print_values(m, seen + other)
    return means


def calculate(scores, panels):
    effects = {}
    for name, terms in TERMS.items():
        for role in ROLES:
            effects[name, role] = {
                p: tuple(sum(c * scores[p, role, m][j] for m, c in terms.items())
                         for j in range(len(METRICS))) for p in panels
            }
        effects[name, "gap"] = {
            p: tuple(a-b for a, b in zip(effects[name, "unseen"][p],
                                          effects[name, "seen"][p])) for p in panels
        }
    # Unit keys are (pair, source, target). Six panels contribute to each mean.
    units = {}
    for k, data in effects.items():
        buckets = defaultdict(list)
        for p, v in data.items():
            buckets[p[:3]].append(v)
        require(len(buckets) == 40 and all(len(v) == 6 for v in buckets.values()), str(k))
        units[k] = {u: mean(v) for u, v in buckets.items()}
    for r in rows("08_pair_direction"):
        u = (int(r["pair"]), r["source"], r["target"])
        verify_vector(r, units[r["effect"], r["role"]][u], "_pp")
    return effects, units


def tables34(units):
    averages, lower = {}, {}
    for r in rows("07_effects"):
        scope, e, role = r["scope"], r["effect"], r["role"]
        selected = [v for u, v in units[e, role].items()
                    if scope == "all" or ((u[0] <= 5) == (scope == "initial"))]
        averages[scope, e, role] = mean(selected)
        lower[scope, e, role] = sum(v[0] < -TOL for v in selected)
        verify_vector(r, averages[scope, e, role], "_pp")
        verify(r, {"negative_F1": lower[scope, e, role], "n_pair_directions": len(selected),
                   "positive_FA": sum(v[1] > TOL for v in selected)})
    print("\nTable 3 (percentage points, unseen)")
    print_values("Effect", ("F1 1-5", "F1 6-10", "F1 all", "FA", "Detect.", "Lower F1"))
    for e in ("mask", "noise", "mask_by_noise", "joint", "KL", "BN", "KL_by_BN",
              "before_cal", "after_cal"):
        v = [averages[s, e, "unseen"][0] for s in ("initial", "added")]
        v.extend(averages["all", e, "unseen"][:3])
        print_values(e, v + [str(lower["all", e, "unseen"]) + "/40"])
    print("\nTable 4 (RNC minus N+S, percentage points, unseen)")
    print_values("Pair set", ("F1 pre", "F1 post", "F1 diff", "FA pre", "FA post", "FA diff"))
    for scope in ("initial", "added", "all"):
        print_values(scope, [averages[scope, e, "unseen"][j] for j in (0, 1)
                             for e in ("before_cal", "after_cal", "change_cal")])
    changes = list(units["change_cal", "unseen"].values())
    q1, _, q3 = quantiles([v[0] for v in changes], method="inclusive")
    print(f"F1 change IQR {q1:.2f} to {q3:.2f}. Signed FA gap decreased in "
          f"{sum(v[1] < -TOL for v in changes)}/40 comparisons.")
    print_values("Mask role gap", averages["all", "mask", "gap"][:3])
    # Compute the absolute gap within each pair and transfer before averaging.
    before = units["before_cal", "unseen"]
    after = units["after_cal", "unseen"]
    signed = {u:after[u][1] - before[u][1] for u in before}
    absolute = {u:abs(after[u][1]) - abs(before[u][1]) for u in before}

    def sign(x):
        return int(x > TOL) - int(x < -TOL)

    print(f"Mean change in signed FA gap: {fmean(signed.values()):+.2f} pp. "
          f"Mean change in absolute FA gap: {fmean(absolute.values()):+.2f} pp. "
          f"Directions differ in {sum(sign(signed[u]) != sign(absolute[u]) for u in before)} of 40.")
    d = [v[1] for v in units["mask", "gap"].values()]
    q1, q2, q3 = quantiles(d, method="inclusive")
    print(f"Mask role gap in FA: {sum(v > TOL for v in d)}/40 positive. "
          f"Q1, median, Q3: {q1:+.2f}, {q2:+.2f}, {q3:+.2f} pp.")



def sensitivity(pairs, effects, units):
    print("\nComposition checks (unseen, percentage points)")
    for r in rows("09_equal_targets"):
        data = units[r["effect"], r["role"]]
        avg = mean([mean([v for u, v in data.items() if u[2] == t])
                    for t in ("P0", "P1", "P2")])
        verify_vector(r, avg, "_pp")
        if r["effect"] == "mask" and r["role"] == "unseen":
            print(f"Equal targets, masking: F1 {avg[0]:+.2f}, FA {avg[1]:+.2f}")
    sets = {seq for seq in combinations(sorted(pairs), 5)
            if all(n == 2 for n in Counter(g for i in seq for g in pairs[i]).values())}
    negative = {}
    for r in rows("10_balanced_selections"):
        seq = tuple(map(int, r["pairs"].split()))
        require(seq in sets, "Unbalanced selection")
        avg = mean([v for u, v in units[r["effect"], r["role"]].items() if u[0] in seq])
        verify_vector(r, avg, "_pp")
        if r["effect"] == "mask" and r["role"] == "unseen":
            negative[seq] = avg[0]
    require(set(negative) == sets and len(sets) == 12, "Incomplete balanced selections")
    print(f"Mask F1 negative in {sum(v < -TOL for v in negative.values())}/12 selections.")
    print_values("Test scope", ("F1", "FA", "Detect.", "BA"))
    for r in rows("11_group_sensitivity"):
        group, selection = r["group"], r["selection"]
        data = effects[r["effect"], r["role"]]
        vals = [v for p, v in data.items() if
                {"omit_pair": group not in pairs[p[0]], "omit_test": p[4] != group,
                 "only_test": p[4] == group}[selection]]
        avg = mean(vals)
        verify_vector(r, avg, "_pp")
        verify(r, {"panels": len(vals)})
        if r["role"] == "unseen" and r["effect"] in ("mask", "joint"):
            if selection == "omit_test" and group == "G4":
                print_values(r["effect"] + " omit G4", avg[:4])
            if selection == "only_test" and r["effect"] == "mask":
                print_values("mask on " + group, avg[:4])


def alarm(p, t, role, m, rule, counts, votes):
    c = counts[p, role, m][t]
    return {"plurality": votes[p, role, m][t] != 0,
            "at_least_half": 2*c[0] <= sum(c),
            "over_half": 2*c[0] < sum(c)}[rule]



def bearing_checks(panels, members, counts, votes):
    print("\nBearing checks on unseen panels")
    misses = Counter()
    for r in rows("12_bearing_rates"):
        m, role, t = r["method"], r["role"], int(r["truth"])
        require(members[r["test_group"]][t] == r["bearing"], r)
        keys = [(p, role, m) for p in panels if p[4] == r["test_group"]]
        c = [counts[k][t] for k in keys]
        detected = sum(votes[k][t] != 0 for k in keys)
        verify(r, {"n_votes": len(keys), "fault_votes": detected,
                   "correct_votes": sum(votes[k][t] == t for k in keys),
                   "fault_window_pct": 100*fmean(1-z[0]/sum(z) for z in c),
                   "correct_window_pct": 100*fmean(z[t]/sum(z) for z in c)})
        if t != 0 and role == "unseen":
            misses["KA22" if r["bearing"] == "KA22" else "other", m] += len(keys)-detected
    for group in ("KA22", "other"):
        print(f"Misses on {group} damaged bearing(s): {misses[group, 'A00']} -> "
              f"{misses[group, 'A11']}")

    for r in rows("13_vote_sensitivity"):
        healthy = r["error"] == "false_alarm"
        a, b = r["before"], r["after"]
        transitions = Counter()
        for p in panels:
            for t in ([0] if healthy else [1, 2]):
                outcome = tuple(alarm(p, t, r["role"], m, r["rule"], counts, votes) == healthy for m in (a, b))
                transitions[outcome] += 1
        resolved, new = transitions[True, False], transitions[False, True]
        old, after = transitions[True, True] + resolved, transitions[True, True] + new
        verify(r, {"n_votes": sum(transitions.values()), "errors_before": old,
                   "errors_after": after, "new": new, "resolved": resolved})
        if r["role"] == "unseen" and (a, b) == ("A00", "A11"):
            print(f"{r['rule']} {r['error']}: {old} -> {after}, {resolved} resolved, {new} new.")
    rescued = [(votes[p, "unseen", "A11"][t], t) for p in panels for t in (1, 2)
               if votes[p, "unseen", "A00"][t] == 0 and votes[p, "unseen", "A11"][t] != 0]
    print(f"Faults detected among prior misses: {len(rescued)}, "
          f"correct ring: {sum(x == t for x,t in rescued)}.")


def ranking_checks(panels, scores, votes, means):
    print("\nRanking checks from supplied panel AUCs (%)")
    for j, label in enumerate(METRICS[6:], 6):
        print(f"{label}: {means['A00','unseen'][j]:.2f} -> {means['A11','unseen'][j]:.2f}")
    for r in rows("14_ring_ordering"):
        m, role = r["method"], r["role"]
        auc = [scores[p, role, m][8] for p in panels]
        q1, q2, q3 = quantiles(auc, method="inclusive")
        v = [votes[p, role, m] for p in panels]
        low, high = sum(x < 10 for x in auc), sum(x > 90 for x in auc)
        verify(r, {"n": len(auc), "mean": fmean(auc), "q25": q1, "median": q2, "q75": q3,
                   "below_10": low, "above_90": high, "swapped": v.count((0, 2, 1)),
                   "correct": v.count((0, 1, 2)), "one_class": sum(len(set(t)) == 1 for t in v),
                   "pair6_mean": fmean(scores[p, role, m][8] for p in panels if p[0] == 6)})
        if (m, role) == ("A11", "unseen"):
            print(f"Ring AUC IQR {q1:.2f} to {q3:.2f}, {low} below 10, {high} above 90.")
    same = [votes[p, "seen", "A00"] for p in panels
            if votes[p, "seen", "A00"] == votes[p, "seen", "A11"]]
    print(f"Seen: {len(same)}/240 unchanged triplets, {same.count((0,2,1))} swapped under both.")


def parameters(panels):
    pairs = set()
    for r in rows("15_parameter_checks"):
        key = panel(dict(r, test_group=r["adapt_group"]))
        models = r["retained"], r["discarded_or_absent"]
        require(float(r["max_nonbuffer_gap"]) == 0 and (key, models) not in pairs, r)
        pairs.add((key, models))
    expected = {(p, m) for p in panels for m in (("BN_only", "N+S"), ("RNC", "A11"))}
    require(pairs == expected, "Parameter checks do not cover all expected runs")
    print(f"Learned-parameter checks with zero gap: {len(pairs)}.")


def exploratory(panels, pairs, members, scores, votes, counts, effects):
    """Build the post hoc analyses directly from exported panels and votes."""
    out = defaultdict(list)
    groups = sorted(members)
    methods = ("A00", "A10", "A01", "A11")
    contrasts = (("A00", "A10"), ("A01", "A11"), ("A00", "A11"))

    # Each p describes a test group. Its partner is the adaptation group for U.
    # U on p and S on partner[p] use the very same fitted models.
    def other(p):
        return p[:4] + (next(g for g in pairs[p[0]] if g != p[4]),)
    partner = {p: other(p) for p in panels}
    require(all(partner[partner[p]] == p for p in panels), "Incomplete exchange")
    seen, unseen = (effects["mask", role] for role in ROLES)
    gap = effects["mask", "gap"]

    def changes(p):
        f1, fa, det, ba = unseen[p][:4]
        return fa, f1, det, ba, gap[p][1]
    def fields(vector):
        return dict(zip(("false_alarm", "macro_f1", "detection", "binary_ba", "gap"), vector))

    # Directional cells, with the test group fixed for the gap calculation.
    for i in groups:
        for j in groups:
            if i == j:
                continue
            cell = [p for p in panels if partner[p][4] == i and p[4] == j]
            require(len(cell) == 12, "Expected 12 panels per direction")
            label = dict(adapt_group=i, test_group=j)
            out["16_directed_mask_pp"].append(dict(**label, **fields(mean(map(changes, cell)))))
            misses = {m: sum(votes[p,"unseen",m][t] == 0 for p in cell for t in (1,2))
                      for m in sorted(methods)}
            out["27_misses_by_direction"].append(dict(**label, **misses))
    for mode in ("adapt_group", "test_group"):
        for g in groups:
            for selection in ("include_only", "omit"):
                subset = [p for p in panels
                          if ((partner[p] if mode == "adapt_group" else p)[4] == g)
                          == (selection == "include_only")]
                out["17_by_group_pp"].append(dict(mode=mode, group=g, selection=selection,
                                                   n=len(subset), **fields(mean(map(changes, subset)))))
    for g in groups:
        subset = [p for p in panels if partner[p][4] != g]
        # Retaining equal weight for all test groups differs from simply dropping one row.
        vector = mean([mean([changes(p) for p in subset if p[4] == j]) for j in groups])
        out["24_omit_pool_equal_test_pp"].append(dict(omitted_pool=g, n=len(subset), **fields(vector)))

    # Index the next set of rows by the group that supplied the adaptation data.
    by_group = defaultdict(list)
    for p in panels:
        pair, source, target, seed, g = p
        by_group[p[:3]+(g,)].append(p)
        clear = all(abs(scores[p,"seen",m][1]) <= TOL for m in methods)
        out["19_fixed_pool_pp"].append(
            dict(pair=pair, source=source, target=target, seed=seed, adapt_group=g,
                 seen_mask=seen[p][1], unseen_mask=unseen[partner[p]][1], all_four_seen_zero=clear))
    for key in sorted(by_group):
        pair, source, target, g = key
        group = by_group[key]
        require(len(group) == 3, "Missing seed")
        diff = fmean(gap[p][1] for p in group)
        label = dict(pair=pair, source=source, target=target)
        out["18_gap_by_test_side_pp"].append(
            dict(**label, test_group=g, gap=diff, positive=diff>TOL, negative=diff < -TOL))
        out["20_fixed_pool_seed_means_pp"].append(
            dict(**label, adapt_group=g, seen=fmean(seen[p][1] for p in group),
                 unseen=fmean(unseen[partner[p]][1] for p in group)))

    # Healthy transitions are paired by adaptation group, not by test group.
    states = ("healthy_both", "new_alarm", "resolved_alarm", "alarm_both")
    def transition(p, role, a, b):
        return states[2*int(votes[p,role,a][0] != 0) + int(votes[p,role,b][0] != 0)]
    for a, b in contrasts:
        table = Counter((transition(p,"seen",a,b), transition(partner[p],"unseen",a,b))
                        for p in panels)
        for start in states:
            out["21_healthy_vote_transitions"].append(
                dict(before=a, after=b, seen_transition=start, **{s: table[start,s] for s in states}))
        for m in (a,b):
            events = [(t, votes[p,"unseen",m][t]) for p in panels for t in (1,2)]
            out["22_damaged_votes"].append(dict(
                before=a, after=b, setting=m, missed=sum(v == 0 for t,v in events),
                correct=sum(t == v for t,v in events), wrong=sum(v not in (0,t) for t,v in events)))

    faults = {members[g][t]: (g,t) for g in groups for t in (1,2)}
    for bearing in sorted(faults):
        g, t = faults[bearing]
        subset = [p for p in panels if p[4] == g]
        require(len(subset) == 48, "Expected 48 evaluations per bearing")
        rates, totals = {}, {}
        for m in methods:
            c = [counts[p,"unseen",m][t] for p in subset]
            rates[m] = 100*fmean(1-z[0]/sum(z) for z in c)
            v = [votes[p,"unseen",m][t] for p in subset]
            totals[m+"_correct"] = v.count(t)
            totals[m+"_missed"] = v.count(0)
        out["23_per_fault"].append(dict(
            bearing=bearing, **{m: rates[m] for m in sorted(methods)},
            mask_pp=fmean(rates[b]-rates[a] for a,b in contrasts[:2]),
            joint_pp=rates["A11"]-rates["A00"], **totals))

    def one_fault(v):
        return len(set(v)) == 1 and v[0] != 0
    for role in ROLES:
        for m in ("A00","A11"):
            v = [votes[p,role,m] for p in panels]
            out["25_vote_patterns"].append(dict(
                role=role, method=m, different=sum(len(set(z)) == 3 for z in v),
                swapped=v.count((0,2,1)), full=v.count((0,1,2)),
                one_class=sum(len(set(z)) == 1 for z in v), one_fault=sum(map(one_fault,v)),
                alarm=sum(z[0] != 0 for z in v)))
    for p in panels:
        pair, source, target, seed, g = p
        a,b = [votes[p,"unseen",m] for m in ("A00","A11")]
        out["26_pattern_transitions"].append(dict(
            pair=pair, source=source, target=target, seed=seed, test_group=g,
            adapt_group=partner[p][4], same_fault_started=one_fault(b) and not one_fault(a),
            new_alarm=a[0] == 0 and b[0] != 0))

    selected = ("false_alarm","detection","detection_auc","margin_auc","binary_ba","macro_f1")
    for name,e in (("noise_off","mask_without_noise"), ("noise_on","mask_with_noise"),
                   ("joint","joint"), ("mask","mask")):
        for scope in ("all","initial","added"):
            vector = mean([effects[e,"unseen"][p] for p in panels
                           if scope == "all" or (p[0] <= 5) == (scope == "initial")])
            out["28_mask_and_ranking_pp"].append(
                dict(scope=scope, effect=name, **{k:vector[METRICS.index(k)] for k in selected}))

    # File 29. Index distributions by the *held-out* group. Rows in file 19
    # identify the adaptation group. The two labels must differ within a pair.
    screened = []
    for record in out["19_fixed_pool_pp"]:
        if record["all_four_seen_zero"]:
            key = panel(dict(record, test_group=record["adapt_group"]))
            screened.append((partner[key][4], record["unseen_mask"]))
    require(len(screened) == 155, "Unexpected size of the zero-false-alarm subset")
    for scope in ["all"] + groups + ["omit_G4_test"]:
        values = [x for test, x in screened
                  if scope in ("all", test) or (scope == "omit_G4_test" and test != "G4")]
        q1, q2, q3 = quantiles(values, method="inclusive")
        out["29_zero_screen_distribution_pp"].append(dict(
            scope=scope, n=len(values), increase=sum(x > TOL for x in values),
            unchanged=sum(abs(x) <= TOL for x in values), decrease=sum(x < -TOL for x in values),
            mean_pp=fmean(values), q25_pp=q1, median_pp=q2, q75_pp=q3,
            min_pp=min(values), max_pp=max(values)))

    # File 30. Count endpoints under three-class plurality before computing
    # percentage-point differences. Correct localization uses all fault votes.
    for metric in ("false_alarm", "detection", "correct_ring"):
        truth = (0,) if metric == "false_alarm" else (1, 2)
        n = len(panels) * len(truth)
        events = {}
        for m in methods:
            events[m] = sum(votes[p, "unseen", m][t] == t if metric == "correct_ring"
                            else votes[p, "unseen", m][t] != 0
                            for p in panels for t in truth)
        mask = ((events["A10"] - events["A00"]) + (events["A11"] - events["A01"])) / 2
        joint = events["A11"] - events["A00"]
        out["30_vote_effects_pp"].append(dict(metric=metric, n_votes=n, **events,
                                             mask_pp=100*mask/n, joint_pp=100*joint/n))

    # File 31. Match each damaged bearing across A00 and A11. Thresholds act
    # on the pooled count of windows assigned to either fault category.
    for rule in ("plurality", "at_least_half", "over_half"):
        states = defaultdict(Counter)
        for p in panels:
            selected = partner[p][4] == "G1" and p[4] == "G4"
            scope = "G1_to_G4" if selected else "other"
            for t in (1, 2):
                outcome = tuple(alarm(p, t, "unseen", m, rule, counts, votes)
                                for m in ("A00", "A11"))
                states[scope][outcome] += 1
                states["all"][outcome] += 1
        for scope, n in (("all", 480), ("G1_to_G4", 24), ("other", 456)):
            z = states[scope]
            require(sum(z.values()) == n, f"Unmatched votes for {scope}")
            gained, lost = z[False, True], z[True, False]
            out["31_detection_transitions"].append(dict(
                rule=rule, scope=scope, n_votes=n, detected_A00=z[True, True] + lost,
                detected_A11=z[True, True] + gained, missed_both=z[False, False],
                recovered=gained, newly_missed=lost, detected_both=z[True, True],
                net_detections=gained - lost))
    return out


def check_derived(tables):
    require(len(tables) == 16, "Expected 16 post hoc summaries")
    for name, calculated in sorted(tables.items()):
        stored = list(rows(name))
        require(len(stored) == len(calculated), "Unexpected number of rows in " + name)
        for i, (r, c) in enumerate(zip(stored, calculated), 2):
            require(list(r) == list(c), "Columns in " + name)
            for key, value in c.items():
                if isinstance(value, float):
                    verify(r, {key:value})
                else:
                    require(r[key] == str(value), f"{name} row {i} column {key}")


def export_derived(tables, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for name, records in sorted(tables.items()):
        with (dest / (name+".csv")).open("x", newline="", encoding="utf-8") as file:
            writer = DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            for record in records:
                writer.writerow({k: f"{v:.10f}" if isinstance(v,float) else v
                                 for k,v in record.items()})


def report(tables, panels, scores, votes):
    print("\nPost hoc contrasts (changes in percentage points)")
    fixed = tables["19_fixed_pool_pp"]
    clear = [r for r in fixed if r["all_four_seen_zero"]]
    print(f"All four settings clear on seen healthy windows: {len(clear)}/{len(fixed)} sets.")
    print(f"Held-out mean mask effect within these sets: {fmean(r['unseen_mask'] for r in clear):+.2f}")

    for r in tables["29_zero_screen_distribution_pp"]:
        print(f"  Test subset {r['scope']:<13} n={r['n']:3d}, up/same/down = "
              f"{r['increase']}/{r['unchanged']}/{r['decrease']}, mean {r['mean_pp']:+.2f}, "
              f"median {r['median_pp']:+.2f}, IQR {r['q25_pp']:+.2f} to {r['q75_pp']:+.2f} pp.")
    print("Held-out plurality votes (changes in percentage points)")
    for r in tables["30_vote_effects_pp"]:
        print(f"  {r['metric']:<13} n={r['n_votes']}, "
              f"mask {r['mask_pp']:+.2f}, joint {r['joint_pp']:+.2f}.")
    print("Paired fault detections, A00 to A11 (counts)")
    for r in tables["31_detection_transitions"]:
        print(f"  {r['rule']:<13} {r['scope']:<9} n={r['n_votes']:3d}, "
              f"recovered {r['recovered']}, newly missed {r['newly_missed']}, "
              f"net {r['net_detections']:+d}.")
    sides = defaultdict(list)
    for r in tables["18_gap_by_test_side_pp"]:
        sides[r["pair"],r["source"],r["target"]].append(r["gap"])
    positive = [v for v in sides.values() if fmean(v) > TOL]
    print(f"Both test groups had positive gaps in {sum(min(v) > TOL for v in positive)} "
          f"of {len(positive)} pair-direction comparisons with positive mean gaps.")
    seed_means = tables["20_fixed_pool_seed_means_pp"]
    nonpos = [r for r in seed_means if r["seen"] <= TOL]
    print(f"No seen increase after averaging seeds: {len(nonpos)}/{len(seed_means)}, "
          f"of which {sum(r['unseen'] > TOL for r in nonpos)} increased on held-out bearings.")
    cells = [r["false_alarm"] for r in tables["16_directed_mask_pp"]]
    print(f"Ordered pairs: {sum(x>TOL for x in cells)} up, {sum(x < -TOL for x in cells)} down, "
          f"{sum(abs(x)<=TOL for x in cells)} unchanged. Median {median(cells):+.2f}, "
          f"range {min(cells):+.2f} to {max(cells):+.2f}.")
    for data, sel in (("10_balanced_selections",None), ("11_group_sensitivity","omit_pair")):
        for role in ("unseen","gap"):
            vals = [float(r["false_alarm_pp"]) for r in rows(data)
                    if r["role"] == role and r["effect"] == "mask" and r.get("selection") == sel]
            print(f"{data} {sel or ''} {role} FA: {min(vals):+.2f} to {max(vals):+.2f}")
    vals = [r["false_alarm"] for r in tables["24_omit_pool_equal_test_pp"]]
    print(f"Omit each adaptation pool, equal test weights: {min(vals):+.2f} to {max(vals):+.2f}")
    both = tables["26_pattern_transitions"]
    print(f"Newly unanimous fault triplets: {sum(r['same_fault_started'] for r in both)}, "
          f"including {sum(r['same_fault_started'] and r['new_alarm'] for r in both)} new alarms.")
    for m in ("A00","A11"):
        for flag in (True, False):
            v = [(t,votes[p,"unseen",m][t]) for p in panels for t in (1,2)
                 if ((p[0]==7 and p[4]=="G4") == flag)]
            print(f"{m} {'G1 to G4' if flag else 'other directions'}: "
                  f"{sum(a!=0 for _,a in v)}/{len(v)} detected, {sum(a==t for t,a in v)} correctly located.")
    g13 = mean([scores[p,"unseen","A11"] for p in panels if p[0]==6])
    print(f"G1/G3 A11: detection {g13[2]:.2f}%, correct {g13[4]:.2f}%, wrong {g13[5]:.2f}%.")


def reciprocal_checks(pairs, panels, effects):
    """Compare reciprocal masking contrasts on healthy-window false alarms."""
    blocks = sorted({p[:4] for p in panels})
    require(len(blocks) == 120, "Expected 10 pairs x 4 transfers x 3 seeds")
    values = []
    for block in blocks:
        i, j = pairs[block[0]]
        left, right = block + (i,), block + (j,)
        # Rows index adaptation pools. Columns index test groups.
        a = effects["mask", "seen"][left][1]
        b = effects["mask", "unseen"][right][1]
        c = effects["mask", "unseen"][left][1]
        d = effects["mask", "seen"][right][1]
        at_fixed_test = (c - a, b - d)
        at_fixed_pool = (b - a, c - d)
        cells = ((a, b), (c, d))
        pool_means = [fmean(row) for row in cells]
        test_means = [fmean(col) for col in zip(*cells)]
        grand = fmean(pool_means)

        def residual(r, t):
            return cells[r][t] - pool_means[r] - test_means[t] + grand

        interaction = (residual(0, 1) + residual(1, 0)
                       - residual(0, 0) - residual(1, 1)) / 2
        paired = fmean(effects["mask", "gap"][k][1] for k in (left, right))
        for val in (fmean(at_fixed_test), fmean(at_fixed_pool), interaction):
            require(isclose(val, paired, abs_tol=TOL, rel_tol=0),
                    "Reciprocal identity failed for " + str(block))
        if block == (1, "P0", "P1", 2):
            for x, expected in zip((a, b, c, d), (-1.25, 15.0, 0.0, 0.0)):
                require(isclose(x, expected, abs_tol=TOL, rel_tol=0),
                        "Worked example changed")
            print(f"S8.3, fixed tests: {c-a:+.2f}, {b-d:+.2f} pp. "
                  f"Fixed fitted sets: {b-a:+.2f}, {c-d:+.2f} pp. "
                  f"Common mean: {paired:+.3f} pp.")
        values.append(paired)
    print(f"Reciprocal identity verified in {len(values)} matched blocks. "
          f"Mean role difference: {fmean(values):+.5f} pp.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Regenerate CSVs 16-31 in a NEW directory.")
    args = parser.parse_args()
    check_integrity()
    pairs, members, scores, votes, counts = read_panels()
    panels = sorted({k[0] for k in scores})
    require(len(panels) == 240, "Unexpected panel count per role")
    means = table2(scores)
    effects, units = calculate(scores, panels)
    tables34(units)
    reciprocal_checks(pairs, panels, effects)
    sensitivity(pairs, effects, units)
    bearing_checks(panels, members, counts, votes)
    ranking_checks(panels, scores, votes, means)
    parameters(panels)
    tables = exploratory(panels, pairs, members, scores, votes, counts, effects)
    check_derived(tables)
    report(tables, panels, scores, votes)
    if args.export:
        export_derived(tables, args.export)
    print("\nPASS. The exported summaries agree with the underlying panel and bearing data.")


if __name__ == "__main__":
    main()
