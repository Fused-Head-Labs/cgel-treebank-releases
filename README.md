# Fused-Head Labs CGEL treebank

CGEL-style constituency trees for naturally occurring English sentences. The snapshot on `main` contains 91,288 model-drafted trees and 299 CGELBank reference trees. Their sentence texts total about 1,777,000 whitespace-delimited words. The drafts have passed structural and surface checks. Each draft records provenance and review status. The drafts have varying levels of manual review.

## Data

| Source | Draft trees | Files |
| --- | ---: | --- |
| Open American National Corpus | 74,911 | `data/oanc-*.cgel` |
| UD English GUM | 6,899 | `data/gum-*.jsonl` |
| UD English EWT | 9,243 | `data/ewt-*.jsonl` |
| CGELBank inputs | 235 | `data/cgelbank-001.cgel` |

`data/cgelbank.cgel` contains the 299 reference trees, with the project's scripted infinitival-*to* revision recorded in their metadata. `data/manifest.json` records checksums, counts, source releases, and the originating treebank revision.

The GUM and EWT files keep the tree structure, source sentence ID and character offsets. The sentence strings stay in the upstream CoNLL-U releases. The restore command produces `.cgel` files with the source spelling. Lemmas, free-text notes and correction strings from the working drafts remain in the local originals. See [source attribution](SOURCES.md).

## Validation

```sh
git clone https://github.com/nert-nlp/cgel.git .deps/cgelbank
git -C .deps/cgelbank checkout --detach d0a2c2d8c522b23d5aa879fc9cb94948f4285b2c
uv run --script check_trees.py --strict --summary-only
```

To reconstruct the source-linked drafts, use UD release 2.16. Place `en_ewt-ud-train.conllu` and `en_ewt-ud-test.conllu` in an `ewt` directory and `en_gum-ud-train.conllu` in a sibling `gum` directory. The restore tool verifies the release files against the manifest. [UD English EWT r2.16](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.16) · [UD English GUM r2.16](https://github.com/UniversalDependencies/UD_English-GUM/tree/r2.16)

```sh
mkdir -p local
uv run --script snapshot.py restore --ud /path/to/ud-english --output local/ud.cgel
uv run --script check_trees.py --strict --summary-only local/ud.cgel
```

## Annotation conventions

[Annotation conventions](CONVENTIONS.md) documents the treatment of infinitival *to*, nonverbal predication, verbless comparative correlatives, deictic temporal nouns, and numerical approximation. It also gives the treebank’s conventions for numeral complements, identifying labels, and coordination.

## Licences

The licence depends on the source a file draws on. Trees drafted over a share-alike corpus keep that corpus's licence.

| Files | Licence |
| --- | --- |
| Python tools (`*.py`) | [Apache 2.0](LICENSE-CODE), copyright 2026 Brett Reynolds |
| Documentation, `data/manifest.json` | [CC BY 4.0](LICENSE) |
| `data/cgelbank*.cgel` | [CC BY 4.0](LICENSE), as for CGELBank |
| `data/oanc-*.cgel` | Trees and metadata [CC BY 4.0](LICENSE). The sentence text is a transparently modified version of Open ANC material under the [Open ANC licence](licenses/OANC.txt). |
| `data/ewt-*.jsonl` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), as for UD English EWT |
| `data/gum-*.jsonl` | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), as for UD English GUM. Not for commercial use. |
| `data/source-credits.json` | as for the corpus each credit describes |

Attribution for each source is in [SOURCES.md](SOURCES.md).
