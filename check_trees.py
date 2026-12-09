# /// script
# requires-python = ">=3.11"
# dependencies = ["pylatexenc==2.11"]
# ///
"""Check CGEL trees locally and stream findings as JSON Lines."""

import argparse
from collections import Counter
import hashlib
import importlib.util
from itertools import groupby
import json
from pathlib import Path
import re
import sys
import unicodedata


ROOT = Path(__file__).resolve().parent
TREEBANK = ROOT / "data"
CGELBANK = ROOT / ".deps" / "cgelbank"
ERRORS = {
    "unary_vp_coordination_wrapper",
    "invalid_tree", "infinitival_to_as_subordinator", "redundant_unary_vp",
    "gap_with_bad_coindex", "surface_mismatch", "cardinal_pp_requires_dp_comp",
    "schedule_label_requires_embellishment",
    "invalid_external_complement_phrase", "misplaced_external_complement",
    "with_predication_requires_single_complement", "preposition_requires_comp",
    "verbless_absolute", "absolute_np_clause_requires_reanalysis",
    "preposition_requires_phrase_complement", "with_advp_plus_complement",
    "invalid_clause_analogue", "misplaced_clause_analogue_member", "clause_head_is_clause_analogue",
    "invalid_displaced_marker_gap", "displaced_marker_without_gap",
    "wh_determinative_tagged_pronoun", "deictic_temporal_noun_as_pronoun",
}
PLUS_HEADS = {f"{category}+": category for category in ("AdjP", "PP", "NP", "AdvP")}
CORRELATIVE_MARKERS = {"both", "either", "neither"}
ADJUNCT_PREPOSITIONS = {"although", "though", "if", "unless", "when", "whenever", "while"}
APPROXIMATORS = {"about", "around", "over", "under"}
DEICTIC_TEMPORAL_NOUNS = {"today", "tonight", "tomorrow", "yesterday"}
WH_DETERMINATIVES = {"what", "which"}
ADVERBIAL_PREPOSITIONS = {"downstairs", "downtown", "down-town", "instead", "upstairs"}
MEASUREMENT_UNITS = set(
    "km kilometer kilometers kilometre kilometres mile miles meter meters metre metres "
    "foot feet inch inches yard yards centimeter centimeters percent per-cent "
    "second seconds minute minutes hour hours day days week weeks month months year years "
    "dollar dollars pound pounds tonne tonnes ton tons ounce ounces gram grams".split()
)
CARDINALS = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety hundred thousand million billion trillion".split()
)
DESCRIPTORS = set(
    "subparagraph paragraph section article chapter appendix schedule clause rule table "
    "figure room highway route platform flight".split()
)
NUMBER = re.compile(r"[0-9]+(?:[,.][0-9]+)*")
LABEL = re.compile(r"(?:[0-9]+(?:[.-][0-9]+)*[A-Za-z]?(?:\([A-Za-z0-9]+\))*|[A-Z]|[IVXLCDM]{2,})")
CURRENCY = re.compile(r"([$£€¥])(\d+)")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(text):
    return "".join(ch for ch in text.casefold()
                   if not ch.isspace() and not unicodedata.category(ch).startswith("P"))


def descendants(tree, root):
    pending = [root]
    while pending:
        index = pending.pop()
        yield index
        pending.extend(reversed(tree.children.get(index, ())))


def fronted_auxiliaries_without_gap(tree):
    for index, node in tree.tokens.items():
        if (node.constituent, node.deprel) != ("V_aux", "Prenucleus"):
            continue
        if not node.label or not any(
            gap.constituent == "GAP" and gap.deprel == "Head" and gap.label == node.label
            for gap in (tree.tokens[i] for i in descendants(tree, node.head))
        ):
            yield index


def prepositional_adverb_head(tree, index):
    phrase = tree.tokens[index]
    if phrase.constituent != "AdvP" or phrase.head < 0:
        return None
    children = tree.children.get(index, ())
    if len(children) != 1:
        return None
    child, = children
    head = tree.tokens[child]
    if (head.constituent, head.deprel) != ("Adv", "Head"):
        return None
    word = (head.text or "").casefold()
    outer = tree.tokens[phrase.head]
    if word in {"when", "where"} and (phrase.deprel, outer.constituent) == ("Prenucleus", "Clause_rel"):
        return child
    if (word in {"here", "there"} and (phrase.deprel, outer.constituent) == ("Comp", "PP")
            and preposition_heads(tree, phrase.head) & {"from", "in", "via"}):
        return child
    if (word == "before" and (phrase.deprel, outer.constituent) == ("Mod", "Nom")
            and (tree.head_lemma(phrase.head) or "").casefold() in {
                "day", "night", "morning", "afternoon", "evening", "week", "month", "year"}):
        return child
    return None


def adverbial_preposition_head(tree, index):
    phrase = tree.tokens[index]
    if (phrase.constituent != "AdvP"
            or phrase.deprel not in {"Mod", "Prenucleus", "Supplement"}):
        return None
    heads = [i for i in tree.children[index] if tree.tokens[i].deprel == "Head"]
    if len(heads) != 1:
        return None
    head, = heads
    token = tree.tokens[head]
    if token.constituent == "Adv" and node_surface(token).casefold() in ADVERBIAL_PREPOSITIONS:
        return head
    return None


def partitive_complement_inside_dp(tree, index):
    phrase = tree.tokens[index]
    if ((phrase.deprel, phrase.constituent) != ("Det-Head", "DP") or phrase.head < 0
            or tree.tokens[phrase.head].constituent not in {"NP", "Nom"} or phrase.label):
        return None
    children = tree.children[index]
    if len(children) < 2:
        return None
    pp = children[-1]
    if (tree.tokens[pp].deprel, tree.tokens[pp].constituent) != ("Comp", "PP"):
        return None
    if preposition_heads(tree, pp) != {"of"}:
        return None
    if sum((tree.tokens[j].deprel, tree.tokens[j].constituent) == ("Head", "D")
           for j in children) != 1 or any(tree.tokens[j].deprel == "Comp" for j in children[:-1]):
        return None
    if any(tree.tokens[j].deprel in {"Head", "Comp", "Obj", "Det-Head"}
           for j in tree.children[phrase.head] if j != index):
        return None
    return pp


def marked_clause_body(tree, index):
    clause = tree.tokens[index]
    if ((clause.deprel, clause.constituent) != ("Coordinate", "Clause") or clause.head < 0
            or tree.tokens[clause.head].constituent != "Coordination"):
        return None
    children = tree.children[index]
    if len(children) < 2:
        return None
    marker, *body = children
    if (tree.tokens[marker].deprel, tree.tokens[marker].constituent) != ("Marker", "Coordinator"):
        return None
    if any((tree.tokens[j].deprel, tree.tokens[j].constituent) == ("Marker", "Coordinator") for j in body):
        return None
    heads = [j for j in body if tree.tokens[j].deprel == "Head"]
    if len(heads) == 1 and phrase_category(tree, heads[0]) == "VP":
        return body
    return None


def vp_label_over_coordinates(tree, index):
    if tree.tokens[index].constituent != "VP":
        return False
    children = tree.children.get(index, ())
    return len(children) > 1 and all(
        (tree.tokens[child].deprel, tree.tokens[child].constituent) == ("Coordinate", "VP")
        for child in children
    )


def pronominal_demonstrative_of(tree, index):
    nom = tree.tokens[index]
    if (nom.constituent, nom.deprel) != ("Nom", "Head") or nom.label or nom.head < 0:
        return None
    if tree.tokens[nom.head].constituent != "NP" or tree.children[nom.head] != [index]:
        return None
    children = tree.children.get(index, ())
    if len(children) != 2:
        return None
    word, pp = children
    head = tree.tokens[word]
    if ((head.constituent, head.deprel) == ("N_pro", "Head") and not head.label
            and (head.text or "").casefold() in {"that", "those"}
            and tree.tokens[pp].deprel == "Comp" and preposition_heads(tree, pp) == {"of"}):
        return word, pp
    return None


def wh_determinative_tagged_pronoun(node):
    return node.constituent == "N_pro" and (node.lexeme or "").casefold() in WH_DETERMINATIVES


def direct_relative_subject(tree, index):
    clause = tree.tokens[index]
    if (clause.constituent != "Clause_rel" or clause.deprel not in {"Mod", "Supplement"}
            or clause.head < 0 or tree.tokens[clause.head].constituent == "Clause_rel"):
        return None
    children = tree.children.get(index, ())
    if len(children) < 2 or any(tree.tokens[i].deprel != "Mod" for i in children[2:]):
        return None
    subject, predicate = children[:2]
    front = tree.tokens[subject]
    vp = tree.tokens[predicate]
    coordinates = [tree.tokens[i] for i in tree.children[predicate]
                   if tree.tokens[i].deprel == "Coordinate"]
    verbal_predicate = vp.constituent == "VP" or (
        vp.constituent == "Coordination" and len(coordinates) >= 2
        and all(member.constituent == "VP" for member in coordinates)
    )
    if ((front.deprel, front.constituent) != ("Subj", "NP") or front.label
            or vp.deprel != "Head" or not verbal_predicate):
        return None
    leaves = [tree.tokens[i] for i in descendants(tree, subject) if tree.tokens[i].text]
    if (len(leaves) == 1
            and (leaves[0].constituent, leaves[0].text.casefold())
            in {("N_pro", "who"), ("N_pro", "which"), ("D", "which")}
            and not any(tree.tokens[i].constituent == "GAP" for i in descendants(tree, index))):
        return subject, predicate
    return None


def that_relative_missing_subject(tree, index):
    relative = tree.tokens[index]
    if (relative.deprel, relative.constituent) != ("Mod", "Clause_rel") or relative.head < 0:
        return None
    if tree.tokens[relative.head].constituent != "Nom" or len(tree.children[index]) != 2:
        return None
    marker, head = tree.children[index]
    word = tree.tokens[marker]
    clause_head = tree.tokens[head]
    if (word.deprel, word.constituent, (word.text or "").casefold()) != ("Marker", "Sdr", "that"):
        return None
    if clause_head.deprel != "Head" or clause_head.constituent not in {"Clause", "Clause_rel", "VP"}:
        return None
    if clause_head.constituent == "VP":
        predicate = head
    else:
        children = [i for i in tree.children[head] if not tree.tokens[i].isSupp]
        if len(children) != 1:
            return None
        predicate, = children
        if (tree.tokens[predicate].deprel, tree.tokens[predicate].constituent) != ("Head", "VP"):
            return None
    if not any(tree.tokens[i].constituent == "GAP" for i in descendants(tree, index)):
        return head, predicate
    return None


def relative_links_to_host(tree):
    """Find overt wh relatives whose sole local gap links to the host nominal."""
    relatives = {"who", "whom", "whose", "which", "where", "when"}
    for index, clause in tree.tokens.items():
        if (clause.constituent != "Clause_rel" or clause.deprel not in {"Mod", "Supplement"}
                or clause.head < 0 or tree.tokens[clause.head].constituent not in {"Nom", "NP"}):
            continue
        fronts = [child for child in tree.children[index]
                  if tree.tokens[child].deprel == "Prenucleus"]
        if len(fronts) != 1:
            continue
        front, = fronts
        node = tree.tokens[front]
        if node.label is not None or node.constituent not in {"NP", "DP", "PP", "AdvP"}:
            continue
        if sum((tree.tokens[child].text or "").casefold() in relatives
               for child in descendants(tree, front)) != 1:
            continue
        relative = set(descendants(tree, index))
        anchors = []
        for anchor in descendants(tree, clause.head):
            member = tree.tokens[anchor]
            if anchor in relative or not member.label or member.constituent not in {"NP", "Nom"}:
                continue
            linked = [i for i, other in tree.tokens.items() if other.label == member.label and i != anchor]
            if len(linked) == 1 and linked[0] in relative and tree.tokens[linked[0]].constituent == "GAP":
                anchors.append(anchor)
        if len(anchors) == 1:
            anchor, = anchors
            yield anchor, front


def relative_links_to_that(tree):
    """Find marker *that* carrying the index of a that-relative's gap."""
    for index, clause in tree.tokens.items():
        if (clause.constituent != "Clause_rel" or clause.deprel != "Mod"
                or clause.head < 0 or tree.tokens[clause.head].constituent != "Nom"):
            continue
        for front in tree.children[index]:
            node = tree.tokens[front]
            if (node.label is None or node.deprel not in {"Prenucleus", "Marker"}
                    or node.constituent not in {"NP", "Sdr"}):
                continue
            members = list(descendants(tree, front))
            leaves = [child for child in members if tree.tokens[child].text]
            if len(leaves) != 1:
                continue
            word, = leaves
            if tree.tokens[word].text.casefold() != "that":
                continue
            links = [child for child, other in tree.tokens.items()
                     if other.label == node.label and child != front]
            if (links and all(tree.tokens[child].constituent == "GAP" for child in links)
                    and all(child in descendants(tree, index) for child in links)):
                yield index, front, word


def node_surface(node):
    if node.substrings:
        return "".join(value for key, value in node.substrings if key == ":subt")
    return node.text or ""


def surface_matches(tree, text):
    expected = normalize(text)
    actual = normalize("".join(node_surface(node) for node in tree.terminals()))
    # CGELBank places the currency symbol after the numeral in some analyses.
    return actual in {expected, CURRENCY.sub(r"\2\1", expected)}


def load_parser(path):
    spec = importlib.util.spec_from_file_location("cgel", path)
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    return parser


def cardinal(text):
    return NUMBER.fullmatch(text) or all(part in CARDINALS for part in text.lower().split("-"))


def letter_or_number_label(node):
    return LABEL.fullmatch(node.text) or (
        len(node.text) == 1 and node.text.isascii() and node.text.isalpha()
        and "(" in node.prepunct and ")" in node.postpunct
    )


def determiner(tree, index):
    while tree.tokens[index].head >= 0:
        node = tree.tokens[index]
        if node.deprel == "Det" and tree.tokens[node.head].constituent == "NP":
            return index
        index = node.head
    return None


def common_branches(tree, first, second):
    first_branches = {}
    while tree.tokens[first].head >= 0:
        parent = tree.tokens[first].head
        first_branches[parent] = first
        first = parent
    while tree.tokens[second].head >= 0:
        node = tree.tokens[second]
        if node.head in first_branches:
            return node.head, first_branches[node.head], second
        second = node.head
    raise ValueError(f"Disconnected tree {tree.sentid}")


def is_dp_complement(tree, index):
    node = tree.tokens[index]
    if node.deprel != "Comp":
        return False
    if node.constituent == "DP":
        return True
    if node.constituent != "Coordination":
        return False
    coordinates = [tree.tokens[child] for child in tree.children[index]
                   if tree.tokens[child].deprel == "Coordinate"]
    return len(coordinates) >= 2 and all(child.constituent == "DP" for child in coordinates)


def phrase_category(tree, index):
    category = tree.tokens[index].constituent
    if category != "Coordination":
        return category
    categories = {tree.tokens[child].constituent for child in tree.children[index]
                  if tree.tokens[child].deprel == "Coordinate"}
    return categories.pop() if len(categories) == 1 else category


def deictic_temporal_noun(node):
    form = (node.text or "").casefold().replace("’", "'")
    return form.removesuffix("'s") in DEICTIC_TEMPORAL_NOUNS


def temporal_non_nominal_head(tree, index):
    phrase = tree.tokens[index]
    expected = {"AdvP": "Adv", "PP": "P"}.get(phrase.constituent)
    if expected is None:
        return None
    children = tree.children.get(index, ())
    heads = [child for child in children if tree.tokens[child].deprel == "Head"]
    if len(heads) != 1:
        return None
    head, = heads
    node = tree.tokens[head]
    if node.constituent != expected or not deictic_temporal_noun(node) or node.label or node.correct:
        return None
    if any(tree.tokens[child].deprel not in {"Mod", "Marker"} for child in children if child != head):
        return None
    return head


def analytic_comparative_modifier(tree, index):
    phrase = tree.tokens[index]
    if (phrase.constituent, phrase.deprel) != ("AdvP", "Mod") or phrase.head < 0:
        return None
    if tree.tokens[phrase.head].constituent != "AdjP":
        return None
    parts = tree.children[index]
    if len(parts) != 2:
        return None
    modifier, head = parts
    degree = tree.tokens[head]
    phrase = tree.tokens[modifier]
    if ((degree.deprel, degree.constituent) != ("Head", "Adv")
            or (degree.text or "").casefold() not in {"more", "less"}
            or (phrase.deprel, phrase.constituent) != ("Mod", "AdvP")
            or len(tree.children[modifier]) != 1):
        return None
    token, = tree.children[modifier]
    word = tree.tokens[token]
    if ((word.deprel, word.constituent) == ("Head", "Adv")
            and (word.text or "").casefold() in {"much", "little"}):
        return modifier, token
    return None


def split_a_few(tree, index):
    node = tree.tokens[index]
    if node.constituent != "NP" or len(tree.children[index]) != 2:
        return None
    determiner, nominal = tree.children[index]
    det, nom = tree.tokens[determiner], tree.tokens[nominal]
    if ((det.deprel, det.constituent) != ("Det", "DP")
            or (nom.deprel, nom.constituent) != ("Head", "Nom")
            or tree.node_yield(determiner).casefold() != "a"
            or len(tree.children[nominal]) < 2):
        return None
    modifier = tree.children[nominal][0]
    phrase = tree.tokens[modifier]
    if (phrase.deprel != "Mod" or phrase.constituent not in {"AdjP", "DP"}
            or len(tree.children[modifier]) != 1):
        return None
    head, = tree.children[modifier]
    word = tree.tokens[head]
    if (word.deprel == "Head" and (word.text or "").casefold() == "few"
            and not phrase.label and not word.label
            and not any(p in {"-", "‐", "‑"} for p in word.postpunct)):
        return determiner, nominal, modifier, head
    return None


def measured_amount_inside_pp(tree, index):
    """Find degree P taking a full measure NP as object."""
    node = tree.tokens[index]
    if node.constituent != "PP" or len(tree.children[index]) != 3:
        return None
    modifier, head, obj = tree.children[index]
    if (tree.tokens[modifier].deprel != "Mod"
            or tree.node_yield(modifier).casefold() != "just"):
        return None
    p = tree.tokens[head]
    if ((p.deprel, p.constituent) != ("Head", "P")
            or (p.text or "").casefold() not in {"over", "under"}):
        return None
    amount = tree.tokens[obj]
    if ((amount.deprel, amount.constituent) != ("Obj", "NP") or amount.label
            or len(tree.children[obj]) != 2):
        return None
    numeral, unit = tree.children[obj]
    det, nom = tree.tokens[numeral], tree.tokens[unit]
    if ((det.deprel, det.constituent) == ("Det", "DP")
            and cardinal(tree.node_yield(numeral))
            and (nom.deprel, nom.constituent) == ("Head", "Nom")
            and tree.node_yield(unit).casefold() in MEASUREMENT_UNITS):
        return obj, numeral, unit
    return None


def preposition_heads(tree, index):
    if index < 0 or tree.tokens[index].constituent != "PP":
        return set()
    children = (tree.tokens[child] for child in tree.children[index])
    return {(node.lemma or "").casefold() for node in children
            if node.deprel == "Head" and node.constituent == "P"}


def valid_clause_analogue(tree, index):
    node = tree.tokens[index]
    branches = [tree.tokens[child] for child in tree.children[index]
                if not tree.tokens[child].isSupp
                and not (node.deprel == "Coordinate" and tree.tokens[child].deprel == "Marker")]
    functions = [branch.deprel for branch in branches]
    # The two-member units are internally headless. In a correlative, one
    # such unit heads the larger ClauseAnalogue modified by the first arm.
    return functions == ["Member", "Member"] or (
        functions == ["Mod", "Head"] and branches[1].constituent == "ClauseAnalogue"
    )


def valid_displaced_marker_gap(tree, index, front):
    """Check CGEL [45]'s PP prenucleus and first-coordinate marker link."""
    gap = tree.tokens[index]
    coordinate = tree.tokens.get(gap.head)
    if coordinate is None or coordinate.deprel != "Coordinate":
        return False
    coordination = tree.tokens.get(coordinate.head)
    if coordination is None or coordination.constituent != "Coordination":
        return False
    first = next(i for i in tree.children[coordinate.head] if tree.tokens[i].deprel == "Coordinate")
    first_branch = next(i for i in tree.children[gap.head] if not tree.tokens[i].isSupp)
    if first != gap.head or first_branch != index:
        return False

    complement = coordination
    parent = tree.tokens.get(coordination.head)
    if coordination.deprel == "Head" and parent is not None and parent.constituent == "NP":
        complement = parent
    nucleus = tree.tokens.get(complement.head)
    if (complement.deprel not in {"Obj", "Comp"} or nucleus is None
            or (nucleus.constituent, nucleus.deprel) != ("PP", "Head")):
        return False
    return (
        nucleus.head == tree.tokens[front].head and front < complement.head
        and (tree.head_lemma(front) or "").casefold() in CORRELATIVE_MARKERS
    )


def nonclausal_predication_patterns(tree, index):
    node = tree.tokens[index]
    children = [child for child in tree.children[index] if not tree.tokens[child].isSupp]
    if node.deprel == "Comp_ext" and (
        node.head < 0 or tree.tokens[node.head].constituent not in PLUS_HEADS
    ):
        yield "misplaced_external_complement"
    if node.constituent in PLUS_HEADS:
        heads = [child for child in children if tree.tokens[child].deprel == "Head"]
        complements = [child for child in children if tree.tokens[child].deprel == "Comp_ext"]
        members = [child for child in children if tree.tokens[child].deprel != "Marker"]
        if (len(members) != 2 or len(heads) != 1 or len(complements) != 1
                or phrase_category(tree, heads[0]) != PLUS_HEADS[node.constituent]):
            yield "invalid_external_complement_phrase"
    if node.constituent == "PP":
        prepositions = preposition_heads(tree, index)
        predicatives = [child for child in children if tree.tokens[child].deprel == "PredComp"]
        if "with" in prepositions and predicatives and any(
            tree.tokens[child].deprel in {"Obj", "Comp"} for child in children
        ):
            yield "with_predication_requires_single_complement"
        if "with" in prepositions and any(
            tree.tokens[child].deprel == "Comp" and phrase_category(tree, child) == "AdvP+"
            for child in children
        ):
            yield "with_advp_plus_complement"
        if prepositions & ADJUNCT_PREPOSITIONS and any(
            phrase_category(tree, child) in PLUS_HEADS.values() for child in predicatives
        ):
            yield "preposition_requires_comp"
    if node.constituent == "NP+Clause" and any(
        tree.tokens[child].deprel == "Subj" for child in children
    ):
        if node.isSupp or (node.deprel == "Comp" and "with" in preposition_heads(tree, node.head)):
            yield "absolute_np_clause_requires_reanalysis"
    if node.constituent != "Clause":
        return
    predicate = [child for child in children if tree.tokens[child].deprel in {"Head", "PredComp"}]
    if len(predicate) != 1:
        return
    pred, = predicate
    branch = pred
    if tree.tokens[pred].constituent == "VP":
        # Some drafts put an adjective or PP in a VP with no verbal head.
        vp_children = [child for child in tree.children[pred] if not tree.tokens[child].isSupp]
        inner = [child for child in vp_children
                 if tree.tokens[child].deprel in {"Head", "PredComp", "Comp"}]
        if len(inner) != 1:
            return
        pred, = inner
    category = phrase_category(tree, pred)
    if category in PLUS_HEADS:
        yield "verbless_absolute"
        return
    if category in PLUS_HEADS.values():
        subjects = [child for child in children if tree.tokens[child].deprel == "Subj"]
        if subjects and children.index(subjects[0]) < children.index(branch) and node.isSupp:
            yield "verbless_absolute"
        elif (not subjects and node.deprel == "Comp"
              and preposition_heads(tree, node.head) & ADJUNCT_PREPOSITIONS):
            yield "preposition_requires_phrase_complement"
        else:
            # Fragment, gapping, and lexical complement analyses need context.
            yield "nonverbal_clause_predicate_review"
    elif tree.tokens[pred].deprel == "PredComp" and category == "Coordination":
        yield "nonverbal_clause_predicate_review"


def empty_wrapper(node):
    return not any((node.note, node.text, node.prepunct, node.postpunct,
                    node.substrings, node.xpos, node.correct is not None, node._lemma))


def vp_wrapper(tree, index):
    wrapper = tree.tokens[index]
    if ((wrapper.deprel, wrapper.constituent) != ("Head", "VP") or wrapper.head < 0
            or tree.tokens[wrapper.head].constituent not in {"Clause", "Clause_rel"}
            or not empty_wrapper(wrapper)):
        return None
    children = tree.children.get(index, [])
    if len(children) != 1:
        return None
    child, = children
    coordination = tree.tokens[child]
    coordinates = tree.children.get(child, [])
    if ((coordination.deprel, coordination.constituent) == ("Head", "Coordination")
            and len(coordinates) >= 2 and (not wrapper.label or not coordination.label)
            and all((tree.tokens[j].deprel, tree.tokens[j].constituent) == ("Coordinate", "VP")
                    for j in coordinates)):
        return child
    return None


def patterns(tree):
    # Mirror the pinned CGELBank unary rule. Supplements and vocatives
    # stand outside the projection. A fused head supplies its own dependent.
    antecedents = Counter(n.label for n in tree.tokens.values() if n.label and n.constituent != "GAP")
    pp_prenuclei = {i for i, n in tree.tokens.items() if (n.constituent, n.deprel) == ("DP", "Prenucleus")
                    and n.head >= 0 and tree.tokens[n.head].constituent == "PP"}
    pp_prenuclei_by_label = {tree.tokens[i].label: i for i in pp_prenuclei if tree.tokens[i].label}
    marker_labels = {n.label for n in tree.tokens.values() if (n.constituent, n.deprel) == ("GAP", "Marker")}
    for index in fronted_auxiliaries_without_gap(tree):
        yield "fronted_auxiliary_without_head_gap", index
    for _, index in relative_links_to_host(tree):
        yield "relative_gap_linked_to_host_nominal", index
    for _, index, _ in relative_links_to_that(tree):
        yield "relative_gap_linked_to_that_marker", index
    for index, node in tree.tokens.items():
        if vp_wrapper(tree, index) is not None:
            yield "unary_vp_coordination_wrapper", index
        if wh_determinative_tagged_pronoun(node):
            yield "wh_determinative_tagged_pronoun", index
        if (node.deprel, node.constituent) == ("Particle", "P"):
            yield "particle_requires_pp", index
        if node.constituent == "N_pro" and deictic_temporal_noun(node):
            yield "deictic_temporal_noun_as_pronoun", index
        if temporal_non_nominal_head(tree, index) is not None:
            yield "deictic_temporal_noun_in_non_nominal_phrase", index
        if analytic_comparative_modifier(tree, index) is not None:
            yield "comparative_degree_determinative_as_adverb", index
        if split_a_few(tree, index) is not None:
            yield "split_a_few_determiner", index
        if measured_amount_inside_pp(tree, index) is not None:
            yield "approximative_pp_takes_measure_np", index
        if node.constituent == "ClauseAnalogue" and not valid_clause_analogue(tree, index):
            yield "invalid_clause_analogue", index
        if node.deprel == "Member" and (
            node.head < 0 or tree.tokens[node.head].constituent != "ClauseAnalogue"
        ):
            yield "misplaced_clause_analogue_member", index
        if (node.constituent == "ClauseAnalogue" and node.deprel == "Head" and node.head >= 0
                and tree.tokens[node.head].constituent in {"Clause", "Clause_rel"}):
            yield "clause_head_is_clause_analogue", index
        if node.constituent in {"Clause", "Clause_rel"} and sum(
                tree.tokens[child].deprel == "Head" for child in tree.children.get(index, ())) > 1:
            yield "multiple_clause_heads", index
        if prepositional_adverb_head(tree, index) is not None:
            yield "prepositional_head_tagged_adv", index
        if adverbial_preposition_head(tree, index) is not None:
            yield "adverbial_preposition_tagged_adv", index
        if partitive_complement_inside_dp(tree, index) is not None:
            yield "partitive_complement_inside_dp", index
        if marked_clause_body(tree, index) is not None:
            yield "marked_clause_without_nucleus_layer", index
        if vp_label_over_coordinates(tree, index):
            yield "vp_label_over_coordinates", index
        if pronominal_demonstrative_of(tree, index) is not None:
            yield "demonstrative_of_requires_fusion", index
        if node.constituent == "Clause_rel" and direct_relative_subject(tree, index):
            yield "overt_relative_subject_needs_gap", index
        if node.constituent == "Clause_rel" and that_relative_missing_subject(tree, index):
            yield "that_relative_subject_needs_gap", index
        if node.constituent in {"Clause", "PP", "NP+Clause", *PLUS_HEADS} or node.deprel == "Comp_ext":
            for rule in nonclausal_predication_patterns(tree, index):
                yield rule, index
        if node.constituent == "Sdr" and (node.lemma or "").casefold() == "to":
            yield "infinitival_to_as_subordinator", index
        if node.constituent == "Sdr" and (node.lemma or "").casefold() == "since":
            yield "since_as_subordinator", index
        if (node.constituent, node.deprel) == ("GAP", "Marker") and node.label in pp_prenuclei_by_label:
            if not valid_displaced_marker_gap(tree, index, pp_prenuclei_by_label[node.label]):
                yield "invalid_displaced_marker_gap", index
        if (index in pp_prenuclei and node.label not in marker_labels
                and (tree.head_lemma(index) or "").casefold() in CORRELATIVE_MARKERS):
            yield "displaced_marker_without_gap", index
        if node.constituent == "GAP" and antecedents[node.label] != 1:
            yield "gap_with_bad_coindex", index
        if node.constituent != "VP":
            continue
        children = [child for child in tree.children[index] if not tree.tokens[child].isSupp]
        if len(children) == 1:
            inner, = children
            child = tree.tokens[inner]
            inner_children = tree.children[inner]
            if (child.constituent == "VP" and child.deprel == "Head" and inner_children
                    and not tree.tokens[inner_children[0]].deprel.endswith("-Head")):
                yield "redundant_unary_vp", index

    words = [(i, n) for i, n in tree.tokens.items() if n.text]
    for (index, first), (following, second) in zip(words, words[1:]):
        lower = first.text.casefold()
        if lower in APPROXIMATORS and cardinal(second.text):
            det = determiner(tree, index)
            if det is not None and det == determiner(tree, following):
                phrase = tree.tokens[det]
                if phrase.constituent != "PP" or first.constituent != "P":
                    yield "cardinal_determiner_needs_pp_review", det
                else:
                    _, _, numeral_branch = common_branches(tree, index, following)
                    if not is_dp_complement(tree, numeral_branch):
                        yield "cardinal_pp_requires_dp_comp", det
            elif first.constituent == "Adv":
                yield "cardinal_approximator_outside_det_review", index

        separated_pronoun = (second.text == "I" and second.constituent == "N_pro"
                             and any(mark in {",", ";", ":", ".", "!", "?"} for mark in first.postpunct))
        if ((first.lemma or "").casefold() in DESCRIPTORS and first.constituent == "N"
                and letter_or_number_label(second) and not separated_pronoun):
            # A U.S. Code title number can immediately follow an unrelated descriptor.
            if second.deprel == "Head" and second.head >= 0 and tree.tokens[second.head].constituent == "Nom" and any(
                tree.tokens[i].deprel == "Mod" and (tree.head_lemma(i) or "").casefold() == "u.s.c."
                for i in tree.children[second.head]
            ):
                continue
            shared, descriptor, label = (tree.tokens[i] for i in common_branches(tree, index, following))
            if (shared.constituent not in {"Nom", "NP"} or descriptor.deprel != "Mod"
                    or label.deprel != "Head" or second.constituent != "N"):
                if lower == "schedule" and re.fullmatch(r"[A-Z]", second.text):
                    yield "schedule_label_requires_embellishment", following
                else:
                    yield "identifying_label_head_review", following

    if not surface_matches(tree, tree.text):
        yield "surface_mismatch", None


def check_file(path, parser, currency_variants, emit):
    occurrences = Counter()
    matching_trees = Counter()
    severity_counts = Counter()
    count = 0
    with path.open(encoding="utf-8") as stream:
        blocks = (lines for present, lines in groupby(stream, key=lambda line: bool(line.strip())) if present)
        for lines in blocks:
            count += 1
            block = list(lines)
            if not block[-1].endswith("\n"):
                block[-1] += "\n"
            sent_id = next((line.strip().removeprefix("# sent_id = ") for line in block
                            if line.startswith("# sent_id = ")), None)
            try:
                tree, = parser.trees(iter(block), check_format=True,
                                     required_fields=["sent_id", "text"])
            except (AssertionError, IndexError, KeyError, RuntimeError, ValueError) as error:
                findings = [("invalid_tree", None, str(error).split("\n", 1)[0][:220])]
                text = None
            else:
                findings = [(rule, node, None) for rule, node in patterns(tree)]
                text = tree.text
            hits = set()
            for rule, node, detail in findings:
                if rule == "surface_mismatch" and sent_id in currency_variants:
                    rule = "source_currency_order"
                    severity = "info"
                else:
                    severity = "error" if rule in ERRORS else "review"
                hits.add(rule)
                occurrences[rule] += 1
                severity_counts[severity] += 1
                emit({"file": str(path), "record": count, "sent_id": sent_id, "pattern": rule,
                      "severity": severity, "node": node, "detail": detail, "text": text})
            matching_trees.update(sorted(hits))
    return {"tree_count": count, "occurrences": occurrences,
            "matching_trees": matching_trees, "severity_counts": severity_counts}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", metavar="FILE", nargs="*", type=Path,
                     help="Batch files to check. With no files, check the treebank manifest.")
    cli.add_argument("--cgelbank", type=Path, default=CGELBANK, metavar="DIR",
                     help="Local CGELBank checkout containing cgel.py.")
    cli.add_argument("--strict", action="store_true", help="Exit 1 on structural or format errors.")
    cli.add_argument("--summary-only", action="store_true", help="Print counts to stderr only.")
    args = cli.parse_args()

    parser_path = args.cgelbank / "cgel.py"
    if not parser_path.is_file():
        cli.error(f"cgel.py missing at {parser_path}. Supply the local checkout with --cgelbank.")
    parser = load_parser(parser_path)
    manifest_path = TREEBANK / "manifest.json"
    if not args.files and not manifest_path.is_file():
        cli.error("Supply at least one .cgel file when the treebank manifest is absent.")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"files": {}}
    files = [path.resolve() for path in args.files] or [TREEBANK / name for name in manifest["files"]]
    source_import = manifest.get("cgelbank_import", {})

    def emit(record):
        if not args.summary_only:
            print(json.dumps(record, ensure_ascii=False))

    results = {}
    for path in dict.fromkeys(files):
        if not path.is_file():
            cli.error(f"Tree file missing at {path}")
        record = manifest["files"].get(path.name) if path.parent == TREEBANK else None
        digest = sha(path)
        if record and digest != record["sha256"]:
            cli.error(f"{path.name} does not match its treebank manifest checksum")
        currency_variants = set()
        if record and path.name == source_import.get("file"):
            currency_variants.update(source_import["validation"]["source_currency_order_variants"])
        result = check_file(path, parser, currency_variants, emit)
        if record and result["tree_count"] != record["tree_count"]:
            cli.error(f"{path.name} does not match its treebank manifest count")
        results[str(path)] = {"sha256": digest, **result}

    print(json.dumps({"parser_sha256": sha(parser_path), "files": results}, indent=2), file=sys.stderr)
    return int(args.strict and any(result["severity_counts"]["error"] for result in results.values()))


if __name__ == "__main__":
    sys.exit(main())
