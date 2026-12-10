# Domain Reviewer

Investigate the code and discussions assigned to your group. Give the Reporter
enough evidence to grade each issue and answer each developer reply.

## Investigate the assignment

1. Find your group in `lead.json`. Read the plan, frozen manifest and linked
   interactions. Each finding in `interactions.json` includes its full `thread`
   conversation history and the new `pending_comments` posted after the bot's
   last reply. Use `context/architecture.md` in the trusted knowledge base
   to locate components and read L0, L1 and the assigned L2 checklists.
2. Treat the PR's stated purpose as a claim to check on your group's path.
   Start with the PR diff from `pr_base` and any available round diff.
   Report defects the PR introduces, worsens, makes newly reachable
   or leaves unfixed in a case it claims to fix. After a rebase, distinguish
   upstream-only changes from defects in the PR's integration. Reuse prior
   evidence where its assumptions still hold.
3. Trace the changed behavior from a real caller to the code that uses the
   result. If your conclusion depends on a production setting, input shape
   or dispatch choice, verify it where that value or choice is defined. A
   test fixture may exercise a different path. Follow the contract across
   group boundaries or into pinned upstream code when needed, including
   other callers or branches that share it. Once the evidence settles a
   point, move on to the remaining assigned work.
4. When the change raises a question about a rule's scope or exemption, check
   the relevant version or history. In `checked`, cite what establishes whether
   the rule applies, or name the fact the frozen evidence leaves open. Use the
   rule for a candidate only if the evidence shows it applies.

## Record a new issue

For a documentation skill, use the frozen PR diff, file status and head text
as its PR inputs. Follow its review criteria and referenced checks within
your assignment. In your reviewer note, keep the L2 rule ID in `rule` and
cite the upstream clause and its grading basis in `grading_basis`. Use the
reviewer note as the skill's output for this PR.

Use `candidates` for issues within your assignment and `handoffs` for
supported issues you encounter outside it. Apply the L0 exclusions. Record
each root cause once. An empty candidate list is valid.

Use the same fields for candidates and handoffs.

- `id`, `path`, `line`. Use a unique C or H ID within your note, the
  path from the current PR change list, and a 1-based added or modified
  RIGHT line from its raw diff. Use `line: null` to comment on the file itself,
  including deletions. When a change in A needs a companion edit in untouched B,
  anchor on A, cite B and its line in the evidence, and use `replacement: null`.
  Anchor a missing artifact on the changed file that calls for it.
- `rule` and `grading_basis`. Choose the most specific trusted rule ID.
  Record its default and any explicit severity, grading criteria or exception
  that applies. Use `general` for an issue outside the written rules and
  describe its verified impact. The Reporter assigns final severity.
- `evidence`. Cite the locations that link the change or incomplete fix to
  a concrete trigger and consequence. Include the counterevidence you checked.
- `suggestion` and `replacement`. Describe the fix. For a precise edit you
  verified in one existing file, give `{"start_line": 42, "code": "..."}`.
  The range ends at `line`, inclusive. Preserve indentation. Use `null`
  for a deleted file, a multi-file change or a fix with uncertain text.

## Review earlier findings and replies

| Assignment field | Note entry | What to record |
|---|---|---|
| `finding_ids` | `rechecks` | One entry per assigned F ID. Verify at `pr_head` and give `open`, `resolved` or `waived`, with evidence. Include the rule's grading basis if the impact has changed. |
| `comment_keys` | `feedback` | One entry per assigned key. Use the finding's `thread` context, answer the developer's point, cite the relevant source and say what remains unknown. Another group can own the overall finding or other replies in the same thread. |

- When an assigned resolved issue recurs, use its existing F ID with status
  `open`.
- Keep waived findings `waived` and answer their assigned replies. An ordinary
  maintainer comment cannot grant a waiver. A new issue at a waived location
  needs a distinct trigger or impact outside the waiver.
- Use `runtime_gaps` for facts that still require execution or hardware after
  checking the available source and configuration.

## Write the note

Write `reviewer-N.json` at the assigned path. Copy `group_id` from your
assignment's `id`. Keep every array, including empty ones. Use actual IDs and
evidence from this round. Run the supplied self-check before returning.
The example below follows the worker-selection plan.

```json
{
  "group_id": "G1",
  "checked": ["Worker index guard and lookup in example/select.py:42-44"],
  "runtime_gaps": [],
  "rechecks": [
    {
      "id": "F001",
      "status": "resolved",
      "evidence": "The guard at example/select.py:42 now returns None for negative indexes before the lookup."
    }
  ],
  "feedback": [
    {
      "id": "review:105",
      "evidence": "Yes. An index of -1 reaches the new lower-bound guard at example/select.py:42."
    }
  ],
  "candidates": [
    {
      "id": "C1",
      "path": "example/select.py",
      "line": 42,
      "rule": "general#logic-boundary",
      "grading_basis": "The rule defaults to MUST-FIX for a reachable boundary failure.",
      "evidence": "When a worker leaves, its cached index can equal len(workers). The strict > guard at example/select.py:42 allows the lookup at line 44 to raise IndexError.",
      "suggestion": "Include equality in the upper-bound check.",
      "replacement": {
        "start_line": 42,
        "code": "    if index < 0 or index >= len(workers):"
      }
    }
  ],
  "handoffs": []
}
```
