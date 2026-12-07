# /// script
# requires-python = ">=3.11"
# dependencies = ["pylatexenc==2.11"]
# ///
"""Export or materialize the source-linked CGEL treebank."""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import date
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
import unicodedata
import xml.etree.ElementTree as ET

from check_trees import CGELBANK, TREEBANK, load_parser
from repair_trees import repair

UD_SOURCE = {"UD English EWT": "ewt", "UD English GUM": "gum"}
SOURCE_NAME = {**UD_SOURCE, "CGELBank": "cgelbank", "Open American National Corpus": "oanc"}
SHARD_SIZE = 2000
ATTR = re.compile(r' :(t|subt|subp|p|l|correct|note|xpos) ("(?:[^"\\]|\\.)*")')
ANCHOR = re.compile(r'(.*?)@(\d+):(\d+)(.*?)')
MODIFICATION = "Fused-Head Labs, {}. Sentence excerpts with CGEL-style syntactic annotations."


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def blocks(stream):
    for present, lines in groupby(stream, key=lambda line: bool(line.strip())):
        if present:
            yield "".join(lines)


def metadata(block):
    return dict(line[2:].split(" = ", 1) for line in block.splitlines() if line.startswith("# ") and " = " in line)


def ud_sentences(corpora, expected):
    result, credits = {}, {}
    for group, files in expected.items():
        for filename, digest in files.items():
            path = corpora / group / filename
            if sha(path) != digest:
                raise ValueError(f"Unexpected release of {filename}")
            doc = None
            with path.open(encoding="utf-8") as inp:
                for block in blocks(inp):
                    meta = metadata(block)
                    if doc := meta.get("newdoc id", doc):
                        credits.setdefault(doc, {}).update({
                            field: meta[f"meta::{field}"] for field in ("author", "title")
                            if f"meta::{field}" in meta})
                    if meta.get("sent_id") and "text" in meta:
                        result[(filename, meta["sent_id"])] = (" ".join(meta["text"].split()), doc)
    return result, credits


def folded(text):
    """An alphanumeric comparison string and offsets into the original."""
    pieces, positions = [], []
    for n, char in enumerate(text):
        part = "".join(c for c in unicodedata.normalize("NFKC", char).casefold() if c.isalnum())
        pieces.append(part)
        positions.extend([n] * len(part))
    return "".join(pieces), positions


def source_link(tree, source_text):
    search_text, positions = folded(source_text)
    cursor = 0
    previous_split = None
    output = []
    for line in tree.draw().splitlines():
        matches = list(ATTR.finditer(line))
        lexical = next((m for m in matches if m.group(1) == "t"), None)
        if lexical is None:
            output.append(line)
            continue
        replacements = []
        token_range = None
        subtoken_cursor = 0
        split_token = any(m.group(1) == "subt" for m in matches)
        for match in matches:
            key, string = match.groups()
            if key == "xpos":
                continue
            if key in {"l", "correct", "note"}:
                replacements.append((match.start(), match.end(), ""))
                continue
            value = json.loads(string)
            if key == "p" and not any(c.isalnum() for c in value):
                continue
            needle, value_positions = folded(value)
            if not needle:
                continue
            begin, stop = (cursor, len(search_text))
            if key in {"subt", "subp"}:
                if token_range is None:
                    raise ValueError("Subtoken outside lexical token")
                begin, stop = subtoken_cursor, token_range[1]
            offset = search_text.find(needle, begin, stop)
            continuing = (key == "t" and split_token and previous_split is not None
                          and previous_split[0] == needle
                          and previous_split[2] < previous_split[1][1])
            if continuing:
                _, (offset, _), _ = previous_split
            if offset < 0 and key == "subt":
                offset = search_text.find(needle, begin)
            if offset < 0:
                if key == "subp" and not any(c.isalnum() for c in value):
                    continue
                raise ValueError(f"Unaligned {key} in {tree.sentid}")
            end = offset + len(needle)
            if key == "t":
                cursor, token_range = max(cursor, end), (offset, end)
                subtoken_cursor = previous_split[2] if continuing else offset
            elif key in {"subt", "subp"}:
                subtoken_cursor = end
                cursor = max(cursor, end)
            else:
                cursor = end
            prefix = value[:value_positions[0]]
            suffix = value[value_positions[-1]+1:]
            anchor = f"{prefix}@{positions[offset]}:{positions[end-1]+1}{suffix}"
            replacements.append((match.start(), match.end(), f" :{key} {json.dumps(anchor)}"))
        previous_split = (folded(json.loads(lexical.group(2)))[0], token_range, subtoken_cursor) \
            if split_token and token_range is not None else None
        for start, end, replacement in reversed(replacements):
            line = line[:start] + replacement + line[end:]
        output.append(line)
    fields = {k: v for k, v in tree.metadata.items() if k not in {"text", "sent"}}
    return {"metadata": fields, "source_sha256": text_sha(source_text), "shape": "\n".join(output)}


def materialize(record, sentences, parser):
    meta = record["metadata"]
    source, _ = sentences[(meta["source_file"], meta["source_id"])]
    if text_sha(source) != record["source_sha256"]:
        raise ValueError(f"Source sentence changed for {meta['sent_id']}")

    def fill(match):
        key, string = match.groups()
        anchor = ANCHOR.fullmatch(json.loads(string)) if key in {"t", "subt", "subp", "p"} else None
        if anchor is None:
            return match.group()
        prefix, lo, hi, suffix = anchor.groups()
        lo, hi = int(lo), int(hi)
        if not 0 <= lo < hi <= len(source):
            raise ValueError(f"Invalid source span for {meta['sent_id']}")
        return f" :{key} {json.dumps(prefix + source[lo:hi] + suffix, ensure_ascii=False)}"

    tree, = parser.parse(ATTR.sub(fill, record["shape"]))
    tree.metadata = {"sent_id": meta["sent_id"], "text": source,
                     "sent": " ".join(tree.sentence(gaps=True).split())}
    tree.metadata.update(meta)
    tree.text = source
    return tree


def structure(tree):
    positions = {node_id: i for i, node_id in enumerate(tree.tokens)}
    return [(node.constituent, node.deprel, node.label, positions.get(node.head, -1))
            for node in tree.tokens.values()]


def oanc_credit(path):
    try:
        root = ET.parse(path).getroot()
    except FileNotFoundError:
        return {}
    except ET.ParseError:
        # A malformed wrapper does not invalidate an intact bibliography.
        section = re.search(r"<fileDesc>.*?</fileDesc>", path.read_text(encoding="utf-8"), re.S)
        if section is None:
            return {}
        description = ET.fromstring(section.group())
    else:
        description = root.find(".//{*}fileDesc")
    if description is None:
        return {}
    result = {}
    for tag in ("title", "author", "publisher", "pubDate"):
        values = list(dict.fromkeys(" ".join(el.itertext()).strip()
                    for el in description.findall(f".//{{*}}{tag}") if "".join(el.itertext()).strip()))
        if values:
            result[tag] = " ".join(values)
    return result


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export(args):
    from check_trees import ERRORS, patterns, surface_matches

    src = args.source
    origin = json.loads((src / "manifest.json").read_text())
    for filename, entry in origin["files"].items():
        if sha(src / filename) != entry["sha256"]:
            raise ValueError(f"Source manifest does not match {filename}")
    source_info = origin["source_collections"]
    expected_ud = {
        "ewt": {"en_ewt-ud-train.conllu": source_info["UD English EWT"]["train_file_sha256"],
                "en_ewt-ud-test.conllu": source_info["UD English EWT"]["file_sha256"]},
        "gum": {"en_gum-ud-train.conllu": source_info["UD English GUM"]["train_file_sha256"]},
    }
    sentences, gum_credits = ud_sentences(args.ud, expected_ud)
    parser = load_parser(args.cgelbank / "cgel.py")
    native, linked, oanc_credits, selected_gum = {}, {}, {}, {}
    counts, repairs, links = Counter(), Counter(), Counter()
    cases = set()
    output = args.destination / "data"
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        src_stream = stack.enter_context((src / "trees.cgel").open(encoding="utf-8"))
        local = stack.enter_context((args.destination / "trees.cgel").open("x", encoding="utf-8"))
        handles = {}

        def shard(group, suffix, n):
            name = f"{group}-{(n - 1)//SHARD_SIZE + 1:03d}.{suffix}"
            if name not in handles:
                handles[name] = stack.enter_context((output / name).open("x", encoding="utf-8"))
            return name, handles[name]

        for block in blocks(src_stream):
            revised, tree = repair(parser, block, repairs, ())
            if tree.sentid in cases:
                raise ValueError(f"Duplicate tree {tree.sentid}")
            cases.add(tree.sentid)
            corpus = tree.metadata["source_corpus"]
            group = SOURCE_NAME[corpus]
            counts[group] += 1
            rendered = revised.rstrip() + "\n\n"
            local.write(rendered)
            if group in {"ewt", "gum"}:
                source_file = tree.metadata["source_file"]
                source_id = tree.metadata["source_id"]
                sentence, doc = sentences[(source_file, source_id)]
                if group == "gum" and doc in gum_credits:
                    selected_gum[doc] = gum_credits[doc]
                record = source_link(tree, sentence)
                joined = materialize(record, sentences, parser)
                if structure(tree) != structure(joined) or not surface_matches(joined, sentence):
                    raise ValueError(f"Reconstructed tree differs for {tree.sentid}")
                if any(rule in ERRORS for rule, _ in patterns(joined)):
                    raise ValueError(f"Reconstruction failed the validator for {tree.sentid}")
                filename, stream = shard(group, "jsonl", counts[group])
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                links[filename] += 1
            else:
                filename, stream = shard(group, "cgel", counts[group])
                stream.write(rendered)
                native[filename] = native.get(filename, 0) + 1
                if group == "oanc":
                    file = tree.metadata["source_file"]
                    if file not in oanc_credits:
                        oanc_credits[file] = oanc_credit((args.oanc / file).with_suffix(".anc"))
    assert len(cases) == origin["files"]["trees.cgel"]["tree_count"]
    (output / "cgelbank.cgel").write_bytes((src / "cgelbank.cgel").read_bytes())
    for name in native:
        with (output / name).open("rb+") as stream:
            stream.seek(-1, 2)
            stream.truncate()
    native["cgelbank.cgel"] = origin["files"]["cgelbank.cgel"]["tree_count"]
    dump(output / "source-credits.json", {"oanc": oanc_credits, "gum": selected_gum})
    manifest = {
        "name": "Fused-Head Labs CGEL treebank", "schema_version": 1,
        "snapshot_commit": args.commit, "upstream_manifest_sha256": sha(src / "manifest.json"),
        "drafts": sum(counts.values()), "draft_source_counts": counts,
        "cgelbank_references": native["cgelbank.cgel"],
        "files": {name: {"tree_count": count, "sha256": sha(output / name)}
                  for name, count in native.items()},
        "source_linked_files": {name: {"tree_count": count, "sha256": sha(output / name)}
                                for name, count in links.items()},
        "source_sentence_releases": expected_ud,
        "source_collections": source_info,
        "cgelbank_import": origin["cgelbank_import"],
        "oanc_modification": MODIFICATION.format(args.date),
        "snapshot_repairs": repairs,
    }
    dump(output / "manifest.json", manifest)
    print(dict(counts), dict(repairs))


def restore(args):
    manifest = json.loads((TREEBANK / "manifest.json").read_text())
    expected = manifest["source_sentence_releases"]
    if args.corpus:
        expected = {args.corpus: expected[args.corpus]}
    sentences, _ = ud_sentences(args.ud, expected)
    parser = load_parser(args.cgelbank / "cgel.py")
    with args.output.open("x", encoding="utf-8") as out:
        for name, info in manifest["source_linked_files"].items():
            if name.split("-", 1)[0] not in expected:
                continue
            file = TREEBANK / name
            if sha(file) != info["sha256"]:
                raise ValueError(f"Changed annotation file {name}")
            count = 0
            with file.open(encoding="utf-8") as inp:
                for line in inp:
                    tree = materialize(json.loads(line), sentences, parser)
                    out.write(tree.draw(include_metadata=True) + "\n\n")
                    count += 1
            if count != info["tree_count"]:
                raise ValueError(f"Wrong tree count for {name}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cgelbank", type=Path, default=CGELBANK)
    actions = cli.add_subparsers(required=True)
    build = actions.add_parser("export")
    build.add_argument("--source", type=Path, required=True)
    build.add_argument("--commit", required=True)
    build.add_argument("--date", type=date.fromisoformat, required=True)
    build.add_argument("--destination", type=Path, required=True)
    build.add_argument("--ud", type=Path, required=True)
    build.add_argument("--oanc", type=Path, required=True)
    build.set_defaults(action=export)
    join = actions.add_parser("restore")
    join.add_argument("--ud", type=Path, required=True)
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--corpus", choices=UD_SOURCE.values())
    join.set_defaults(action=restore)
    args = cli.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
