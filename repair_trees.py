# /// script
# requires-python = ">=3.11"
# dependencies = ["pylatexenc==2.11"]
# ///
"""Write a checked copy of the draft treebank and queue syntactic review cases."""

import argparse
from collections import Counter
from contextlib import nullcontext
from itertools import groupby
import json
from pathlib import Path
import string

from check_trees import (
    CGELBANK, ERRORS, adverbial_preposition_head, analytic_comparative_modifier, deictic_temporal_noun, descendants, direct_relative_subject,
    fronted_auxiliaries_without_gap,
    load_parser, marked_clause_body, measured_amount_inside_pp, node_surface, normalize,
    partitive_complement_inside_dp, patterns,
    prepositional_adverb_head, pronominal_demonstrative_of,
    preposition_heads, relative_links_to_host, relative_links_to_that, split_a_few, surface_matches,
    temporal_non_nominal_head, that_relative_missing_subject,
    vp_label_over_coordinates, vp_wrapper, wh_determinative_tagged_pronoun,
)


BARE_COMPLEMENT_AUXILIARIES = frozenset(
    "can can't could couldn't do does did don't doesn't didn't "
    "may might must mustn't shall should shouldn't will won't would wouldn't".split()
)
BE = frozenset("am are is was were aren't isn't wasn't weren't".split())
HAVE = frozenset("has have had hasn't haven't hadn't".split())


def available_index(tree):
    used = {node.label for node in tree.tokens.values() if node.label}
    return next((letter for letter in string.ascii_lowercase if letter not in used), None)


def restore_question_tag(tree, index, branch):
    aux = tree.tokens[index]
    outer = aux.head
    if tree.tokens[outer].deprel != "Supplement" or tree.children[outer] != [index, branch]:
        return False
    nucleus = None
    subject = branch
    if (tree.tokens[branch].deprel, tree.tokens[branch].constituent) == ("Head", "Clause"):
        if len(tree.children[branch]) != 1:
            return False
        nucleus = branch
        subject, = tree.children[branch]
    node = tree.tokens[subject]
    if node.deprel != "Subj":
        return False
    words = [tree.tokens[i] for i in descendants(tree, subject) if tree.tokens[i].text]
    if (len(words) != 1 or words[0].constituent != "N_pro"
            or not any(set(p) & {"?", ".", "!"} for p in words[0].postpunct)):
        return False
    label = available_index(tree)
    if label is None:
        return False
    next_index = max(tree.tokens) + 1
    if nucleus is None:
        nucleus = next_index
        tree.add_token(None, "Head", "Clause", nucleus, outer)
        tree.children[outer].remove(subject)
        tree.children[nucleus] = [subject]
        node.head = nucleus
        next_index += 1
    tree.add_token(None, "Head", "VP", next_index, nucleus)
    tree.add_token(None, "Head", label, next_index + 1, next_index)
    aux.label = label
    return True


def restore_flat_inverted_head(tree, index, siblings, verb):
    """Restore the VP of a flat existential or an additive clause with ellipsis."""
    aux = tree.tokens[index]
    outer = aux.head
    clause = tree.tokens[outer]
    children = tree.children[outer]
    start = children.index(siblings[0])
    end = start + len(siblings)
    if children[start:end] != siblings or any(not tree.tokens[i].isSupp for i in children[end:]):
        return False
    first, second, third = siblings
    subject = second if first == index else third
    np = tree.tokens[subject]
    if (np.deprel, np.constituent) != ("Subj", "NP"):
        return False

    connective = None
    displaced = None
    if first == index and verb in BE:
        if (tree.tokens[third].deprel, tree.tokens[third].constituent) != ("DisplacedSubj", "NP"):
            return False
        words = [tree.tokens[i] for i in descendants(tree, subject) if tree.tokens[i].text]
        if len(words) != 1 or words[0].constituent != "N_pro" or words[0].text.casefold() != "there":
            return False
        displaced = third
    elif second == index:
        if (tree.tokens[first].deprel, tree.tokens[first].constituent) != ("Prenucleus", "AdvP"):
            return False
        words = [tree.tokens[i] for i in descendants(tree, first) if tree.tokens[i].text]
        if len(words) != 1 or words[0].text.casefold() != "so":
            return False
        if (clause.deprel != "Coordinate" or clause.head < 0
                or tree.tokens[clause.head].constituent != "Coordination" or start != 1):
            return False
        marker = tree.tokens[children[0]]
        if (marker.deprel, marker.constituent, (marker.text or "").casefold()) != ("Marker", "Coordinator", "and"):
            return False
        connective = first
    else:
        return False

    label = available_index(tree)
    if label is None:
        return False
    scope = outer
    following = children[end:]
    next_index = max(tree.tokens) + 1
    if connective is not None:
        scope = next_index
        tree.add_token(None, "Head", "Clause", scope, outer)
        tree.children[outer] = [children[0], scope, *following]
        tree.children[scope] = [connective, index]
        tree.tokens[connective].deprel = "Mod"
        tree.tokens[connective].head = aux.head = scope
        next_index += 1
    else:
        del children[start + 1:]
    nucleus, predicate, gap = range(next_index, next_index + 3)
    tree.add_token(None, "Head", "Clause", nucleus, scope)
    tree.children[nucleus] = [subject]
    np.head = nucleus
    tree.add_token(None, "Head", "VP", predicate, nucleus)
    tree.add_token(None, "Head", label, gap, predicate)
    if displaced is not None:
        tree.children[predicate].append(displaced)
        tree.tokens[displaced].head = predicate
        children.extend(following)
    aux.label = label
    return True


def vp_head(tree, index):
    while tree.tokens[index].constituent == "VP":
        heads = [i for i in tree.children[index] if tree.tokens[i].deprel == "Head"]
        if len(heads) != 1:
            return None
        index, = heads
    return index


def restore_inverted_auxiliary(tree, index):
    """Restore a head gap in an inverted clause with an identifiable predicate."""
    node = tree.tokens[index]
    outer_index = node.head
    outer = tree.tokens[outer_index]
    verb = (node.text or "").casefold().replace("’", "'")
    if verb == "'s" and any(tree.tokens[i].deprel == "PredComp"
                           for i in descendants(tree, outer_index)):
        verb = "is"
    if (verb not in BARE_COMPLEMENT_AUXILIARIES | BE | HAVE
            or node.label or outer.constituent != "Clause"):
        return False
    siblings = [i for i in tree.children[outer_index]
                if not tree.tokens[i].isSupp and tree.tokens[i].deprel != "Marker"]
    if len(siblings) == 3 and restore_flat_inverted_head(tree, index, siblings, verb):
        return True
    preceding = siblings[:siblings.index(index)]
    separate_front = False
    tail = []
    if preceding:
        prior = tree.tokens[preceding[-1]]
        phrase_categories = {"NP", "DP", "AdvP", "AdjP", "PP"}
        coordinated_front = (prior.constituent == "Coordination" and all(
            tree.tokens[i].deprel == "Coordinate" and tree.tokens[i].constituent in phrase_categories
            for i in tree.children[preceding[-1]]
        ))
        # Retain the fronted phrase and its established link in the outer clause.
        # The inverted auxiliary and its nucleus become the head clause.
        separate_front = (prior.deprel == "Prenucleus" and prior.label is not None
                          and (prior.constituent in phrase_categories or coordinated_front)
                          and has_local_gap(tree, outer_index, prior.label))
        ordinary_modifiers = preceding[:-1] if separate_front else preceding
        if any(tree.tokens[i].deprel != "Mod" for i in ordinary_modifiers):
            return False
    siblings = siblings[len(preceding):]
    if separate_front and siblings:
        last = tree.tokens[siblings[-1]]
        if (last.deprel, last.constituent, last.label) == ("Mod", "GAP", prior.label):
            tail.append(siblings.pop())
    if len(siblings) < 2:
        return False
    if len(siblings) == 2 and restore_question_tag(tree, index, siblings[1]):
        return True
    if separate_front:
        outer_children = tree.children[outer_index]
        scope_start = outer_children.index(index)
        scope_end = scope_start + len(siblings)
        if (outer_children[scope_start:scope_end] != siblings
                or any(i not in tail and not tree.tokens[i].isSupp for i in outer_children[scope_end:])):
            return False
    flat = len(siblings) >= 3
    nucleus = outer_index if flat else siblings[1]
    flat_predicative = False
    if flat:
        subject, predicate, *adjuncts = siblings[1:]
        candidate = tree.tokens[predicate]
        flat_predicative = (verb in BE and candidate.deprel == "PredComp"
                            and candidate.constituent in {"AdjP", "NP", "PP", "GAP"}
                            and all(tree.tokens[i].deprel == "Mod" for i in adjuncts))
        if adjuncts and not flat_predicative:
            return False
        children = tree.children[nucleus]
        start = children.index(subject)
        end = start + len(siblings) - 1
        if (children[start:end] != siblings[1:]
                or any(not tree.tokens[i].isSupp for i in children[end:])):
            return False
    else:
        head = tree.tokens[nucleus]
        children = [i for i in tree.children[nucleus] if not tree.tokens[i].isSupp]
        if ((head.deprel, head.constituent) != ("Head", "Clause") or len(children) < 2
                or any(not separate_front or (tree.tokens[i].deprel, tree.tokens[i].constituent,
                                             tree.tokens[i].label) != ("Mod", "GAP", prior.label)
                       for i in children[2:])):
            return False
        subject, predicate = children[:2]
    vp = tree.tokens[predicate]
    coordinated = (vp.deprel, vp.constituent) == ("Head", "Coordination")
    subject_words = [tree.tokens[i].text.casefold() for i in descendants(tree, subject)
                     if tree.tokens[i].text]
    if (tree.tokens[subject].deprel != "Subj"
            or not (flat_predicative or coordinated or (vp.deprel, vp.constituent) == ("Head", "VP"))
            or not subject_words):
        return False
    roles = Counter(tree.tokens[i].deprel for i in tree.children[predicate] if not tree.tokens[i].isSupp)
    extraposed = roles.pop("ExtraposedSubj", 0)
    existing_predicative = (verb in BE and roles["PredComp"] + roles["DisplacedSubj"] == 1
                            and roles.keys() <= {"PredComp", "DisplacedSubj", "Mod"}
                            and (not extraposed or (extraposed == 1 and roles["PredComp"] == 1
                                                    and subject_words == ["it"])))
    possessive_have = (verb in HAVE and roles["Obj"] == 1 and roles.keys() <= {"Obj", "Mod"}
                       and not extraposed and any(tree.tokens[i].deprel == "Obj"
                                                  and tree.tokens[i].constituent == "NP"
                                                  for i in tree.children[predicate]))
    forms = {"VBN"} if verb in HAVE else {"VBG", "VBN"} if verb in BE else {None, "VB"}
    predicates = [predicate]
    predicate_head = vp_head(tree, predicate)
    if predicate_head is not None and tree.tokens[predicate_head].constituent == "Coordination":
        predicates = [i for i in tree.children[predicate_head] if not tree.tokens[i].isSupp]
        if len(predicates) < 2 or any((tree.tokens[i].deprel, tree.tokens[i].constituent) != ("Coordinate", "VP")
                                      for i in predicates):
            return False
    verbal_complement = True
    for part in predicates:
        index_of_head = vp_head(tree, part)
        if index_of_head is None or tree.tokens[index_of_head].constituent not in {"V", "V_aux"}:
            verbal_complement = False
            break
        head = tree.tokens[index_of_head]
        word = (head.text or "").casefold()
        inferred = head.xpos is None and ((verb in BE and (word.endswith("ing")
                                                          or (head.constituent == "V_aux" and word == "gonna")))
                                          or (verb in HAVE and (word.endswith("ed") or word == "been")))
        if head.xpos not in forms and not inferred:
            verbal_complement = False
            break
    if not (flat_predicative or existing_predicative or possessive_have or verbal_complement):
        return False
    label = available_index(tree)
    if label is None:
        return False

    next_index = max(tree.tokens) + 1
    if separate_front:
        scope = next_index
        tree.add_token(None, "Head", "Clause", scope, outer_index)
        tree.children[outer_index].pop()
        tree.children[outer_index][scope_start:scope_end] = [scope]
        tree.children[scope] = siblings.copy()
        for member in siblings:
            tree.tokens[member].head = scope
        if flat:
            nucleus = scope
        next_index += 1
    if flat:
        start = tree.children[nucleus].index(subject)
        tree.add_token(None, "Head", "Clause", next_index, nucleus)
        tree.children[nucleus].pop()
        tree.children[nucleus][start:start + len(siblings) - 1] = [next_index]
        nucleus = next_index
        tree.children[nucleus] = [subject]
        tree.tokens[subject].head = nucleus
        next_index += 1
        if flat_predicative:
            tree.add_token(None, "Head", "VP", next_index, nucleus)
            tree.children[next_index] = [predicate, *adjuncts]
            for member in tree.children[next_index]:
                tree.tokens[member].head = next_index
            predicate = next_index
            next_index += 1
        else:
            tree.children[nucleus].append(predicate)
            vp.head = nucleus
    if flat_predicative or existing_predicative or possessive_have:
        tree.add_token(None, "Head", label, next_index, predicate)
        tree.children[predicate].insert(0, tree.children[predicate].pop())
    else:
        new_vp = next_index
        gap, complement = new_vp + 1, new_vp + 2
        position = tree.children[nucleus].index(predicate)
        tree.add_token(None, "Head", "VP", new_vp, nucleus)
        tree.children[nucleus].pop()
        tree.children[nucleus][position] = new_vp
        tree.add_token(None, "Head", label, gap, new_vp)
        tree.add_token(None, "Comp", "Clause", complement, new_vp)
        tree.children[complement] = [predicate]
        vp.head = complement
    node.label = label
    return True


def restore_relative_subject(tree, index):
    """Project a relative clause nucleus from an overt subject who or which."""
    branches = direct_relative_subject(tree, index)
    if branches is None:
        return False
    subject, predicate = branches
    body = [predicate, *tree.children[index][2:]]
    front = tree.tokens[subject]
    label = available_index(tree)
    if label is None:
        return False
    nucleus = max(tree.tokens) + 1
    tree.add_token(None, "Head", "Clause_rel", nucleus, index)
    tree.add_token(None, "Subj", label, nucleus + 1, nucleus)
    tree.children[index] = [subject, nucleus]
    tree.children[nucleus].extend(body)
    for member in body:
        tree.tokens[member].head = nucleus
    front.deprel, front.label = "Prenucleus", label
    return True


def relink_that_relative(tree, index, front, word):
    host = tree.tokens[index].head
    siblings = tree.children[host]
    heads = [i for i in siblings if tree.tokens[i].deprel == "Head"]
    if len(heads) != 1 or tree.tokens[heads[0]].label:
        return False
    head, = heads
    category = tree.tokens[head].constituent
    if category != "Nom" and (category != "N" or siblings != [head, index]):
        return False
    # Collapse the old pronominal projection only if its empty nodes are bare.
    projections = [i for i in descendants(tree, front) if i != word]
    for member in projections:
        node = tree.tokens[member]
        if (len(tree.children[member]) != 1
                or (node.label and member != front) or node.note or node.prepunct
                or node.postpunct or node.substrings or node.correct is not None):
            return False
    if category == "N":
        inner = max(tree.tokens) + 1
        tree.add_token(None, "Head", "Nom", inner, host)
        siblings.pop()
        siblings[0] = inner
        tree.tokens[head].head = inner
        tree.children[inner] = [head]
        head = inner
    marker = tree.tokens[word]
    tree.tokens[head].label = tree.tokens[front].label
    marker.label = None
    marker.deprel, marker.constituent, marker.head = "Marker", "Sdr", index
    tree.children[index][tree.children[index].index(front)] = word
    for member in projections:
        del tree.tokens[member]
        del tree.children[member]
    return True


def restore_that_relative_subject(tree, index):
    bounds = that_relative_missing_subject(tree, index)
    if bounds is None:
        return False
    nucleus, predicate = bounds
    host = tree.tokens[index].head
    children = tree.children[host]
    preceding = children[:children.index(index)]
    heads = [i for i in preceding if tree.tokens[i].deprel in {"Head", "Det-Head"}]
    if len(heads) != 1:
        return False
    anchor, = heads
    token = tree.tokens[anchor]
    fused = (token.deprel, token.constituent) == ("Det-Head", "DP")
    wrap = token.deprel == "Head" and token.constituent in {"N", "N_pro", "N@flat"}
    if token.label or (not wrap and not fused and token.constituent not in {"Nom", "Coordination"}):
        return False
    if wrap and any(i != anchor and tree.tokens[i].deprel not in {"Mod", "Compounding"} for i in preceding):
        return False
    label = available_index(tree)
    if label is None:
        return False
    next_index = max(tree.tokens) + 1
    if wrap:
        following = children[len(preceding):]
        tree.add_token(None, "Head", "Nom", next_index, host)
        tree.children[host] = [next_index, *following]
        tree.children[next_index] = preceding
        for member in preceding:
            tree.tokens[member].head = next_index
        anchor = next_index
        next_index += 1
    if nucleus == predicate:
        nucleus = next_index
        tree.add_token(None, "Head", "Clause_rel", nucleus, index)
        marker = tree.children[index][0]
        tree.children[index] = [marker, nucleus]
        tree.children[nucleus] = [predicate]
        tree.tokens[predicate].head = nucleus
        next_index += 1
    tree.tokens[nucleus].constituent = "Clause_rel"
    tree.add_token(None, "Subj", label, next_index, nucleus)
    tree.children[nucleus].insert(0, tree.children[nucleus].pop())
    tree.tokens[anchor].label = label
    return True


def restore_bare_adjunct_relative(tree, index):
    """Restore bare adjunct relatives after reason or in by the time."""
    relative = tree.tokens[index]
    if (relative.deprel, relative.constituent) != ("Mod", "Clause_rel"):
        return False
    host = relative.head
    if host < 0 or tree.tokens[host].constituent != "Nom":
        return False
    heads = [i for i in tree.children[host] if tree.tokens[i].deprel == "Head"]
    if len(heads) != 1:
        return False
    head, = heads
    direct = tree.tokens[head].constituent == "N"
    if direct and tree.children[host] != [head, index]:
        return False
    anchor = host if direct else head
    nominal = tree.tokens[anchor]
    if nominal.constituent != "Nom" or nominal.label:
        return False
    word = head
    while tree.tokens[word].constituent == "Nom":
        heads = [i for i in tree.children[word] if tree.tokens[i].deprel == "Head"]
        if len(heads) != 1:
            return False
        word, = heads
    noun = tree.tokens[word]
    if noun.constituent != "N" or (noun.lemma or "").casefold() not in {"reason", "time"}:
        return False
    if noun.lemma.casefold() == "time":
        np = tree.tokens[host].head
        if np < 0 or tree.tokens[np].constituent != "NP" or tree.tokens[np].deprel not in {"Comp", "Obj"}:
            return False
        pp = tree.tokens[np].head
        if pp < 0 or tree.tokens[pp].constituent != "PP" or not any(
            (tree.tokens[i].deprel, tree.tokens[i].constituent, (tree.tokens[i].lemma or "").casefold())
            == ("Head", "P", "by") for i in tree.children[pp]
        ):
            return False
        determiners = [i for i in tree.children[np] if tree.tokens[i].deprel == "Det"]
        if len(determiners) != 1 or [tree.tokens[i].text.casefold() for i in descendants(tree, determiners[0])
                                      if tree.tokens[i].text] != ["the"]:
            return False
    branches = tree.children[index]
    if len(branches) == 1 and (tree.tokens[branches[0]].deprel, tree.tokens[branches[0]].constituent) == (
        "Head", "Clause",
    ):
        branches = tree.children[branches[0]]
    if [(tree.tokens[i].deprel, tree.tokens[i].constituent) for i in branches] != [("Subj", "NP"), ("Head", "VP")]:
        return False
    if has_local_gap(tree, index):
        return False
    label = available_index(tree)
    if label is None:
        return False
    if direct:
        anchor = max(tree.tokens) + 1
        tree.add_token(None, "Head", "Nom", anchor, host)
        tree.children[host] = [anchor, index]
        tree.children[anchor] = [head]
        tree.tokens[head].head = anchor
    tree.add_token(None, "Mod", label, max(tree.tokens) + 1, branches[1])
    tree.tokens[anchor].label = label
    return True


def remove_wrapper(tree, wrapper, child):
    middle, target = tree.tokens[wrapper], tree.tokens[child]
    parent = middle.head
    siblings = tree.children[parent]
    siblings[siblings.index(wrapper)] = child
    target.head = parent
    target.label = target.label or middle.label
    del tree.children[wrapper], tree.tokens[wrapper]


def collapse_unary_vp(tree, index):
    inner, = [i for i in tree.children[index] if not tree.tokens[i].isSupp]
    child = tree.tokens[inner]
    if any((child.label, child.note, child.text, child.prepunct, child.postpunct,
            child.substrings, child.xpos, child.correct is not None, child._lemma)):
        return False
    position = tree.children[index].index(inner)
    children = tree.children.pop(inner)
    tree.children[index][position:position + 1] = children
    for member in children:
        tree.tokens[member].head = index
    del tree.tokens[inner]
    return True


def has_local_gap(tree, index, label=None):
    return any(tree.tokens[i].constituent == "GAP" and
               (label is None or tree.tokens[i].label == label)
               for i in descendants(tree, index))


def gap_triage(tree, ud_relatives):
    recognized = 0
    for index, node in tree.tokens.items():
        parent = tree.tokens.get(node.head)
        if node.constituent == "Clause_rel" and (parent is None or parent.constituent != "Clause_rel"):
            recognized += 1
            if not has_local_gap(tree, index):
                yield "relative_without_gap", index
        if (node.deprel == "Prenucleus" and node.constituent in {"NP", "PP", "AdjP", "AdvP"}
                and (node.constituent != "NP" or parent.constituent == "Clause_rel" or node.label)
                and (not node.label or not has_local_gap(tree, node.head, node.label))):
            yield "fronted_phrase_without_matching_gap", index
        if (node.constituent == "PP_strand" and not has_local_gap(tree, index)):
            yield "stranded_pp_without_gap", index
    if ud_relatives > recognized:
        yield "ud_has_more_relative_clauses", None


def ud_relative_counts(paths):
    counts = Counter()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            sentid = None
            for line in stream:
                if line.startswith("# sent_id = "):
                    sentid = line.strip().split(" = ", 1)[1]
                elif not line.strip():
                    sentid = None
                elif sentid is not None and line[0].isdigit():
                    fields = line.split("\t")
                    if len(fields) == 10 and fields[7] == "acl:relcl":
                        counts[path.name, sentid] += 1
    return counts


def gap_signature(tree):
    """Compare gap position, function and overt span independently of index names."""
    anchors = {}
    gaps = []
    cursor = 0

    def visit(index):
        nonlocal cursor
        node = tree.tokens[index]
        start = cursor
        if node.constituent == "GAP":
            gaps.append((start, node.deprel, node.label))
            return
        cursor += len(normalize(node_surface(node)))
        for child in tree.children.get(index, ()):
            visit(child)
        if node.label:
            anchors[node.label] = (start, cursor)

    visit(tree.get_root())
    return Counter((position, role, anchors.get(label)) for position, role, label in gaps)


def lexical_key(tree):
    return normalize("".join(node_surface(node) for node in tree.terminals()))


def reference_gaps(parser, path):
    if path is None:
        return {}
    with path.open(encoding="utf-8") as stream:
        return {(tree.text, lexical_key(tree)): gap_signature(tree)
                for tree in parser.trees(stream, check_format=True)}


def read_tree(parser, block):
    tree, = parser.trees(iter(block.splitlines(keepends=True)), check_format=True)
    return tree


def surface_leaves(tree):
    return [(node.text, node.prepunct, node.postpunct, node.substrings, node.correct)
            for node in tree.terminals() if node.text is not None]


def join_split_clause_head(tree, index):
    children = tree.children[index]
    heads = [child for child in children if tree.tokens[child].deprel == "Head"]
    if len(heads) != 2:
        return False
    nucleus, vp = heads
    if (tree.tokens[nucleus].constituent != "Clause" or tree.tokens[vp].constituent != "VP"
            or children.index(vp) != children.index(nucleus) + 1):
        return False
    roles = {tree.tokens[child].deprel for child in tree.children[nucleus]}
    if "Subj" not in roles or "Head" in roles:
        return False
    children.remove(vp)
    tree.children[nucleus].append(vp)
    tree.tokens[vp].head = nucleus
    return True


def flatten_wrapped_adjunct(tree, index):
    children = tree.children[index]
    heads = [i for i in children if tree.tokens[i].deprel == "Head"]
    if len(heads) != 2:
        return False
    wrapper, predicate = heads
    node = tree.tokens[wrapper]
    if (node.constituent != "Clause" or node.label or node.note
            or node.prepunct or node.postpunct or len(tree.children[wrapper]) != 1):
        return False
    adjunct, = tree.children[wrapper]
    mod = tree.tokens[adjunct]
    if (mod.deprel not in {"Mod", "Supplement"}
            or not preposition_heads(tree, adjunct) & {"if", "once", "when", "where", "while"}
            or not any(tree.tokens[i].constituent == "Clause" for i in tree.children[adjunct])):
        return False
    category = tree.tokens[predicate].constituent
    if category == "Clause":
        if (children.index(predicate) != children.index(wrapper) + 1
                or not {"Head", "Subj"} <= {
                    tree.tokens[i].deprel for i in tree.children[predicate]}):
            return False
        children.remove(wrapper)
        tree.children[predicate].insert(0, adjunct)
        mod.head = predicate
    elif category == "VP":
        if not any(tree.tokens[i].deprel == "Subj"
                   for i in children[children.index(wrapper) + 1:children.index(predicate)]):
            return False
        children[children.index(wrapper)] = adjunct
        mod.head = index
    else:
        return False
    del tree.children[wrapper]
    del tree.tokens[wrapper]
    return True


def normalize_wh_determinatives(tree):
    """Project a determiner-head DP at each formerly pronominal wh word."""
    candidates = [(index, node) for index, node in tree.tokens.items()
                  if wh_determinative_tagged_pronoun(node)]
    if not candidates:
        return 0
    next_index = max(tree.tokens) + 1
    for index, word in candidates:
        if word.head < 0 or word.deprel not in {"Head", "Head-Prenucleus"} or tree.children.get(index):
            raise ValueError(f"Unhandled wh determinative structure at node {index}")
        parent = word.head
        siblings = tree.children[parent]
        position = siblings.index(index)
        dp = next_index
        next_index += 1
        tree.tokens[dp] = type(word)("Det-Head", "DP", parent)
        tree.children[dp] = [index]
        replacement = dp
        # Keep the relative fusion on the phrase and the determiner fusion inside it.
        if word.deprel == "Head-Prenucleus":
            replacement = next_index
            next_index += 1
            tree.tokens[replacement] = type(word)("Head-Prenucleus", "NP", parent)
            tree.tokens[dp].head = replacement
            tree.children[replacement] = [dp]
        tree.tokens[replacement].label = word.label
        siblings[position] = replacement
        word.constituent = "D"
        word.deprel = "Head"
        word.head = dp
        word.label = None
    return len(candidates)


def normalize_temporal_nouns(tree):
    changes = Counter()
    for index in list(tree.tokens):
        node = tree.tokens[index]
        if node.constituent == "N_pro" and deictic_temporal_noun(node):
            node.constituent = "N"
            changes["deictic_temporal_noun"] += 1
        head = temporal_non_nominal_head(tree, index)
        if head is not None:
            nominal = max(tree.tokens) + 1
            rule = {"AdvP": "temporal_adverb_to_np", "PP": "temporal_preposition_to_np"}[node.constituent]
            node.constituent = "NP"
            tree.tokens[head].constituent = "N"
            tree.add_token(None, "Head", "Nom", nominal, index)
            tree.children[index] = [nominal if child == head else child for child in tree.children[index]
                                    if child != nominal]
            tree.children[nominal] = [head]
            tree.tokens[head].head = nominal
            changes[rule] += 1
    return changes


def repair(parser, block, counts, approved):
    tree = read_tree(parser, block)
    before = Counter(rule for rule, _ in patterns(tree) if rule in ERRORS)
    changes = Counter()
    if "wh-determinative" in approved:
        if normalized := normalize_wh_determinatives(tree):
            changes["wh_determinative"] += normalized
    if "unary" in approved:
        coordinations = [i for rule, i in patterns(tree) if rule == "unary_vp_coordination_wrapper"]
        for index in reversed(coordinations):
            if (child := vp_wrapper(tree, index)) is not None:
                remove_wrapper(tree, index, child)
                changes["unary_vp_coordination"] += 1
        unary = [i for rule, i in patterns(tree) if rule == "redundant_unary_vp"]
        for index in reversed(unary):
            if collapse_unary_vp(tree, index):
                changes["unary_vp"] += 1
    if "inversion" in approved:
        for index in list(fronted_auxiliaries_without_gap(tree)):
            if restore_inverted_auxiliary(tree, index):
                changes["inversion"] += 1
    if "relative-subject" in approved:
        for index, node in list(tree.tokens.items()):
            if node.constituent == "Clause_rel" and (restore_relative_subject(tree, index)
                                                       or restore_that_relative_subject(tree, index)):
                changes["relative_subject"] += 1
    if "relative-link" in approved:
        for anchor, front in relative_links_to_host(tree):
            tree.tokens[front].label = tree.tokens[anchor].label
            tree.tokens[anchor].label = None
            changes["relative_link"] += 1
    if "that-link" in approved:
        for index, front, word in list(relative_links_to_that(tree)):
            if relink_that_relative(tree, index, front, word):
                changes["that_link"] += 1
    if "adjunct-relative" in approved:
        for index in list(tree.tokens):
            if restore_bare_adjunct_relative(tree, index):
                changes["bare_adjunct_relative"] += 1
    if "split-clause-head" in approved:
        clauses = [i for rule, i in patterns(tree) if rule == "multiple_clause_heads"]
        for index in reversed(clauses):
            if join_split_clause_head(tree, index) or flatten_wrapped_adjunct(tree, index):
                changes["split_clause_head"] += 1
    if "temporal-pronoun" in approved:
        changes.update(normalize_temporal_nouns(tree))
    if "comparative-degree" in approved:
        for index in tree.tokens:
            parts = analytic_comparative_modifier(tree, index)
            if parts is not None:
                modifier, token = parts
                tree.tokens[modifier].constituent = "DP"
                tree.tokens[token].constituent = "D"
                changes["comparative_degree"] += 1
    if "a-few" in approved:
        for index in list(tree.tokens):
            parts = split_a_few(tree, index)
            if parts is None:
                continue
            det, nominal, quantifier, word = parts
            tree.children[nominal].remove(quantifier)
            tree.children[quantifier].insert(0, det)
            tree.children[index][0] = quantifier
            d_phrase = tree.tokens[quantifier]
            d_phrase.constituent = "DP"
            d_phrase.deprel = "Det"
            d_phrase.head = index
            tree.tokens[det].head = quantifier
            tree.tokens[det].deprel = "Mod"
            tree.tokens[word].constituent = "D"
            changes["a_few_determiner"] += 1
    if "measure-approximation" in approved:
        for index in list(tree.tokens):
            parts = measured_amount_inside_pp(tree, index)
            if parts is None:
                continue
            obj, numeral, unit = parts
            # Reuse the PP and NP projections and exchange their positions.
            pp, np = tree.tokens[index], tree.tokens[obj]
            parent, function = pp.head, pp.deprel
            if parent >= 0:
                siblings = tree.children[parent]
                siblings[siblings.index(index)] = obj
            np.head, np.deprel = parent, function
            pp.head, pp.deprel = obj, "Det"
            tree.children[obj] = [index, unit]
            tree.children[index][-1] = numeral
            tree.tokens[numeral].head = index
            tree.tokens[numeral].deprel = "Comp"
            changes["measure_approximation"] += 1
    if "prepositional-head" in approved:
        for index in tree.tokens:
            child = prepositional_adverb_head(tree, index)
            if child is not None:
                tree.tokens[index].constituent = "PP"
                tree.tokens[child].constituent = "P"
                changes["prepositional_head_category"] += 1
    if "adverbial-preposition" in approved:
        for index in tree.tokens:
            child = adverbial_preposition_head(tree, index)
            if child is not None:
                tree.tokens[index].constituent = "PP"
                tree.tokens[child].constituent = "P"
                changes["adverbial_preposition"] += 1
    if "partitive-complement" in approved:
        for index in tree.tokens:
            pp = partitive_complement_inside_dp(tree, index)
            if pp is not None:
                host = tree.tokens[index].head
                tree.children[index].remove(pp)
                siblings = tree.children[host]
                siblings.insert(siblings.index(index) + 1, pp)
                tree.tokens[pp].head = host
                changes["partitive_complement"] += 1
    if "coordinate-clause" in approved:
        for index in list(tree.tokens):
            body = marked_clause_body(tree, index)
            if body is not None:
                nucleus = max(tree.tokens) + 1
                tree.add_token(None, "Head", "Clause", nucleus, index)
                tree.children[index][1:] = [nucleus]
                tree.children[nucleus] = body
                for child in body:
                    tree.tokens[child].head = nucleus
                changes["coordinate_clause_nucleus"] += 1
    if "particle-pp" in approved:
        for index, particle in list(tree.tokens.items()):
            if (particle.deprel, particle.constituent) != ("Particle", "P") or particle.head < 0:
                continue
            parent = particle.head
            siblings = tree.children[parent]
            phrase = max(tree.tokens) + 1
            tree.add_token(None, "Particle", "PP", phrase, parent)
            siblings.pop()
            siblings[siblings.index(index)] = phrase
            tree.children[phrase] = [index]
            particle.head = phrase
            particle.deprel = "Head"
            changes["particle_pp"] += 1
    if "vp-coordination" in approved:
        for index in list(tree.tokens):
            if vp_label_over_coordinates(tree, index):
                tree.tokens[index].constituent = "Coordination"
                changes["vp_coordination_category"] += 1
    if "demonstrative-fusion" in approved:
        for index, node in tree.tokens.items():
            if parts := pronominal_demonstrative_of(tree, index):
                word, pp = parts
                node.constituent = "DP"
                node.deprel = "Det-Head"
                tree.tokens[word].constituent = "D"
                tree.children[index].remove(pp)
                tree.children[node.head].append(pp)
                tree.tokens[pp].head = node.head
                changes["demonstrative_fusion"] += 1
    if "since-preposition" in approved:
        for rule, marker in patterns(tree):
            if rule != "since_as_subordinator":
                continue
            clause = tree.tokens[marker].head
            if clause < 0 or tree.tokens[clause].constituent != "Clause":
                continue
            children = tree.children[clause]
            if len(children) != 2 or children[0] != marker:
                continue
            comp = tree.tokens[children[1]]
            if (comp.deprel, comp.constituent) == ("Head", "Clause"):
                tree.tokens[clause].constituent = "PP"
                tree.tokens[marker].constituent = "P"
                tree.tokens[marker].deprel = "Head"
                comp.deprel = "Comp"
                changes["since_category"] += 1
    if not changes:
        return block, tree
    revised = read_tree(parser, tree.draw(include_metadata=True) + "\n")
    after = Counter(rule for rule, _ in patterns(revised) if rule in ERRORS)
    original = read_tree(parser, block)
    if (after - before or surface_leaves(revised) != surface_leaves(original)
            or not surface_matches(revised, tree.text)):
        counts["held_repairs"] += sum(changes.values())
        return block, original
    revised.metadata["sent"] = " ".join(revised.sentence(gaps=True).split())
    counts.update(changes)
    counts["changed_trees"] += 1
    return revised.draw(include_metadata=True) + "\n", revised


def run(parser, source, destination, queue, ud, references, approved):
    counts = Counter()
    hits = Counter()
    output_stream = destination.open("x", encoding="utf-8") if destination else nullcontext()
    with (source.open(encoding="utf-8") as stream,
          output_stream as output,
          queue.open("x", encoding="utf-8") as cases):
        for present, lines in groupby(stream, key=lambda line: bool(line.strip())):
            block = "".join(lines)
            if not present:
                if output:
                    output.write(block)
                continue
            revised, tree = repair(parser, block, counts, approved)
            if output:
                output.write(revised)
            counts["trees"] += 1
            meta = tree.metadata
            hints = ud[meta.get("source_file"), meta.get("source_id")]
            findings = [*patterns(tree), *gap_triage(tree, hints)]
            difference = {}
            key = (tree.text, lexical_key(tree)) if references else None
            if key in references:
                counts["compared_with_reference"] += 1
                draft = gap_signature(tree)
                reference = references[key]
                if draft != reference:
                    findings.append(("cgelbank_gap_analysis_differs", None))
                    difference = {"draft_only": list((draft - reference).elements()),
                                  "reference_only": list((reference - draft).elements())}
            if findings:
                hits.update(rule for rule, _ in findings)
                record = {"sent_id": tree.sentid, "source": meta.get("source_corpus"),
                          "run": meta.get("run"), "findings": findings}
                if difference:
                    record["reference_gap_difference"] = difference
                cases.write(json.dumps(record) + "\n")
                counts["queued_trees"] += 1
    return {"counts": counts, "findings": hits}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--output", type=Path, help="Write a revised copy at an unused path.")
    cli.add_argument("--queue", required=True, type=Path)
    cli.add_argument("--ud", nargs="*", type=Path, default=[])
    cli.add_argument("--reference", type=Path, help="Use exact sentence matches for gap triage.")
    cli.add_argument("--repair", nargs="*",
                     choices=["unary", "inversion", "relative-subject", "relative-link", "that-link",
                              "adjunct-relative", "split-clause-head", "prepositional-head",
                              "vp-coordination", "demonstrative-fusion", "since-preposition",
                              "temporal-pronoun", "comparative-degree", "a-few",
                              "measure-approximation", "particle-pp", "adverbial-preposition",
                              "partitive-complement", "coordinate-clause", "wh-determinative"],
                     default=[])
    args = cli.parse_args()
    if args.repair and args.output is None:
        cli.error("--repair requires --output")
    if args.queue.exists() or (args.output and (args.output == args.queue or args.output.exists())):
        cli.error("output and queue must name two unused paths")
    parser = load_parser(CGELBANK / "cgel.py")
    report = run(parser, args.input, args.output, args.queue, ud_relative_counts(args.ud),
                 reference_gaps(parser, args.reference), args.repair)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
