# Composite result plan labels

## Goal

Render each terminal automatic-routing result against the original sub-request
that created it. A module may appear more than once, so module name is not a
result identity.

## Data contract

For terminal task snapshots, the frontend reads:

- `snapshot.result.plan[]`: ordered plan records with `task_id`, `label`, and
  module metadata;
- `snapshot.result.results[]`: module result records with `step_id`.

`result.step_id === plan.task_id` is the only association used for plan-driven
ordering and labels. The frontend does not infer a match from `module_name`.

## Presentation

1. Keep every valid result record, including repeated calls to one module.
2. Emit mapped results in `plan[]` order.
3. Append valid results that do not match a plan record in their original
   result-array order so malformed or transitional snapshots do not hide an
   outcome.
4. Use a non-empty plan `label` as the result card heading. If the plan or
   label is unavailable, retain the existing module display title.
5. Keep the module identity visible in the card metadata and preserve all
   single-module and evidence-panel behavior.

## Compatibility and failure handling

Legacy snapshots may have no `result.plan`, labels, or step IDs. They retain
the current result-array order and existing module-title fallback. Invalid plan
records and invalid results are ignored independently; an invalid mapping never
prevents another valid result from rendering.

## Tests

Regression coverage will prove that:

- reversed result records render in plan order;
- repeated `visual_qa` entries retain distinct labels and both cards render;
- absent plans or labels fall back to the existing module display title.
