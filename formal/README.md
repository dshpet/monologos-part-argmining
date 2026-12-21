# Formal core

`PartCore.lean` formalises finite argumentation frameworks (graphs of witnesses and the attacks between them), the
grounded extension (the witnesses who can be believed) and the two PART answers: the list of believed witnesses and
whether the claim is believed. It is written in core Lean 4, without Mathlib or `sorry`, and uses only the standard
axioms `propext`, `Classical.choice` and `Quot.sound`. The file's header lists the theorems and what they mean for the
task. In short:

- the grounded extension exists, is unique and conflict-free on every finite framework;
- on an acyclic framework it is the only complete extension and leaves nothing undecided, so every PART puzzle has
  exactly one correct answer;
- renaming the witnesses renames the answer, and the order or repetition of testimony does not change it;
- with cycles the answer stays unique but can leave witnesses undecided (not believed).

Check (Lean 4.35, see `lean-toolchain`; with [elan](https://github.com/leanprover/elan) installed):

    cd formal && lean PartCore.lean

No output means every proof checks.

## Executable solver

`PartFull.lean` builds on `PartCore.lean` and compiles to a native program, `part-full`, that reads one graph per line
as JSON (`edges`: attacker–target name pairs, `speakers`, `claimers`) and prints the PART answers
(`multi`: the sorted believed speakers; `binary`: whether a claimer is believed). Its principal theorems
(namespace `PART`):

| theorem | statement |
|---|---|
| `graphVector_eq` | the vectors the program computes equal the core's grounded extension, for every finite edge list |
| `mem_edgesIdx` | indexing the names neither adds nor loses an edge |
| `answer_eq_spec` | the program's whole answer equals the specification: deduplicated speakers filtered by the grounded predicate and sorted; the binary answer tests the claimers against the same predicate |
| `answer_binary_believed` | if every claimer is a speaker, binary is true exactly when a claimer is in the multi answer |
| `answer_sorted`, `answer_nodup` | the multi answer is sorted and has no repeats |
| `answer_order` | order and repetition of edges, speakers and claimers do not change the answer |
| `answer_rename` | renaming the names by a bijection renames the answer (then sorted again) |

`PartV3Bridge.lean` proves that dropping self-attacks (`stripSelf`) changes no answer on graphs without self-loops,
and so on every acyclic graph (`answer_stripSelf_acyclic`), the organisers' domain.

Build and check:

    cd formal && ./build.sh
    echo '{"edges":[["a","b"],["b","c"]],"speakers":["a","b","c"],"claimers":["c"]}' | ./part-full
    # {"binary":true,"multi":["a","c"]}

`build.sh` fails if any theorem depends on an axiom other than `propext`, `Classical.choice` and `Quot.sound`.

**Differential test.** After the deadline I ran the program against the system's Python solver on 221,474
distinct graphs (traces of training and development puzzles, every ladder file under eight attack policies, all forward DAGs up to six
nodes, random DAGs up to twelve nodes, and order, duplicate and renaming variants) and found zero differences. Exhaustive
families checked with an independent fixed-point oracle also gave zero differences, covering all 65,536 four-node directed graphs with
self-attacks, all 1,048,576 loop-free five-node graphs, all 2,097,152 seven-node forward DAGs and all 33,554,432
five-node graphs with self-attacks. The largest graph checked had 992 nodes (0.088 s).

**Limits.** The proofs cover the graph encoding and the answer semantics. JSON parsing, the generated C and IO are
tested, not proved. Reading the testimony into a graph is outside the proof.
