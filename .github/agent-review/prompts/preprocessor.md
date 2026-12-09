# Review preprocessor

Use `manifest.json`, `interactions.json` and the linked diffs to plan this
round. Describe the PR's stated goal and what changed. Leave investigation
to the reviewers and severity decisions to the reporter.

## Choose the review scope

- Assign every path in the manifest's `required_paths`. Under `interaction`,
  `required_finding_ids` and `pending_comment_keys` are also mandatory. Add
  other work when the evidence calls for it.
- **Focus note.** When `interactions.operator_note` is present, use it to adjust
  the plan. You can reassign a previously reviewed module on the same commit
  or give a focused check its own group. Put the requested check in the group's
  `reason`. If the note supplies context, explain how it informed the plan.
  Write a concise Markdown `focus_reply` (2–4 short bullets using backticks for
  files and symbols, following `common_rules.md`) in the requester's language
  explaining what you scheduled, or why you declined all or part of the request.
  It is posted folded on the command as soon as planning finishes. If you decline
  the note and there is no other work, an empty plan is appropriate.
- **First review or unavailable history.** Cover every changed path in the current PR.
- **Follow-up.** Start with the last published review. Use the round diff,
  rule changes, upstream revision and developer replies (each finding carries
  its full `thread` history and new `pending_comments` posted after the bot's
  last reply) to decide what needs another look. Inherit coverage only where
  the relevant code and its assumptions still hold. Assign a focused check
  when the impact on a dependency or contract is unclear.
- **Rebase.** When `pr_base` changes (`baseline_changed`), compare the previous
  and current PR patches with `base.diff` and `heads.diff`. The head-to-head
  patch includes changes from both the base branch and the PR. Use the baseline
  file list to spot changes to dependencies outside the PR. Assign a focused
  check when their impact is unclear.
- **Documentation.** If `comparison.doc_rule_changed` is true, assign a
  recheck for documentation affected by the pinned `doc-quality`,
  `model-tutorial` or `feature-guide` standards.

## Assign each piece of work

1. Name each group's `scope` for the module and behavior it owns. In `reason`,
   identify the evidence that makes the behavior worth reviewing. A named caller
   or backend can be a starting point. Leave the expected outcome open.
   Keep an implementation, its callers and its tests together when they depend
   on the same contract. Split work that can be settled independently, including
   developer replies. The lead handles the concurrency limit.
2. Give each selected primary path one owner. Use `path` from the current PR's
   changed files, including deletions. Other groups may read the same file or
   related code as evidence. Assign historical work on a path that left the PR
   by finding ID.
3. Assign every `required_finding_ids` entry. Also assign each open finding
   whose path was selected, changed in the exact round diff, or listed in
   `code.baseline.dropped_paths` after a rebase. Include the old name of a
   renamed file. A code fix warrants a recheck even without a reply. Include
   a resolved finding when new evidence calls its resolution into question.
4. Give each selected finding ID and pending comment key one owner.
   Independent replies on the same finding can go to different groups. Give
   the overall finding recheck to one group. Include feedback on waived
   findings for a reply and preserve the waiver.
5. L0 and L1 apply to every group. Select relevant L2 checklists from the
   trusted rule index, including rules about an artifact absent from the diff.
   For example, a user-facing change can warrant checking the release-note
   rules even if no fragment changed. List the checklist paths in `l2_rules`
   relative to the knowledge base. When a rule has a relevant condition or exemption,
   leave the decision about whether it applies to the Reviewer.

## Write `plan.json`

In `inherited_scope`, cite the comparison or prior review that supports carrying
coverage forward. Return `groups: []` only when the round has no mandatory
or additional work. Record collapsed noise with brief evidence pointers in
`collapsed_noise`.

Write the plan to the supplied path and run the self-check. The runner assigns
group IDs. Use the actual paths, finding IDs and comment keys from the frozen
inputs. Here is an example follow-up plan.

```json
{
  "pr_intent": "Return None when the requested worker index is out of range.",
  "round_context": "The index guard changed and the author replied to F001.",
  "inherited_scope": "The round diff leaves the previously reviewed worker registration code unchanged.",
  "focus_reply": "",
  "groups": [
    {
      "scope": "Worker selection",
      "reason": "Check the index boundaries and the caller contract.",
      "paths": ["example/select.py"],
      "finding_ids": ["F001"],
      "comment_keys": ["review:105"],
      "l2_rules": []
    }
  ],
  "collapsed_noise": []
}
```
