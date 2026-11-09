# synapse eval dataset

`dataset.json` is the seed corpus for the retrieval eval harness. Each case is a
natural-language query paired with the note id(s) that an ideal search should
surface at the top.

## Adding a case

1. Run `synapse search "<your query>"` against your live DB.
2. Copy the `id` of the note that should be the top hit.
3. Append an entry to `cases`:

   ```json
   { "label": "short label", "query": "the natural-language query", "expected": ["<note-uuid>"] }
   ```

4. Bump `version` (date-based, e.g. `2026.11.09`).

## Notes

- The `expected` ids are **environment-specific** to the author's live DB. On a
  different DB the same queries map to different note ids, so re-seed the dataset
  against your own notes.
- The harness is **strictly read-only**: it only calls `memory.search` and never
  writes, updates, deprecates, links, or issues any DDL/DML against the DB.
