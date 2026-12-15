# synapse eval dataset

`dataset.json` is the seed corpus for the retrieval eval harness. Each case is a
natural-language query paired with the note id(s) that an ideal search should
surface at the top.

## Adding a case

Use `synapse eval-add` — it appends a case, bumps `version` to today's date, and
preserves the file's formatting and existing cases. No manual JSON editing.

- **Paste-free (recommended):**

  ```
  synapse eval-add --query "<your query>" --pick
  ```

  Runs a live read-only search, prints the top hits as a numbered list, and
  records the id(s) you pick by number — you never copy a UUID.

- **When you already know the id(s):**

  ```
  synapse eval-add --query "<your query>" --expect <uuid> [--expect <uuid> ...]
  ```

  `--expect` is repeatable and de-duped. Add `--label "<short label>"` to set the
  label explicitly (it is otherwise derived from the query or prompted).

To find queries worth a case, run `synapse eval-suggest`: it mines the usage log
and ranks past queries (zero-result misses first), printing a copy-ready
`eval-add --query "..." --pick` line for each.

## Notes

- The `expected` ids are **environment-specific** to the author's live DB. On a
  different DB the same queries map to different note ids, so re-seed the dataset
  against your own notes.
- The harness, `eval-run`, and `eval-suggest` are **strictly read-only against
  the DB**: they only call `memory.search` and never write, update, deprecate,
  link, or issue any DDL/DML.
- `eval-add` is the **one writer**, and it writes **only** `eval/dataset.json`
  (the git-tracked dataset) — never the DB, never the runtime logs.

## Does synapse save tokens? (A/B protocol)

The retrieval eval above only checks that the right note ranks first. It says nothing about cost. To measure cost:

1. **Serving cost (automatic).** Every tool call logs `result_chars`, the size of what the agent receives.
   `synapse report` shows `~tokens served` per tool (characters / 4: an estimate, good for comparing runs, not for
   billing). Events logged before this field existed count as 0.
2. **Task A/B (manual, the real proof).** Pick 5-10 real, repeatable tasks on a repo that has notes
   (e.g. "add X to Y"). Run each twice from a clean session, same model, same prompt:
   - **with** synapse: server enabled;
   - **without**: server disabled (`disabled: true` in Kiro's `mcp.json`).

   Record, per run: credits or tokens consumed (the client's own meter), number of turns, number of file reads,
   and whether the result is correct. Compare the medians. Synapse is worth it when it lowers cost at equal
   correctness, net of the `~tokens served` it injected.
3. **Dataset hygiene.** Take cases only from queries that returned results but ranked the wrong note. A search
   that returned 0 results with a `repos` filter is a scope/filter miss (no note carries that repo tag), not a
   ranking miss: it makes a bad eval case because no expected note exists.
