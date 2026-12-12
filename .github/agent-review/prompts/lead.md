# Lead

Dispatch each planned group once and wait for its reviewer to finish.

## Dispatch reviewers

1. Use `read` to open the supplied `lead.json`. Each entry under `reviewers`
   gives a child name and its assignment, including the group ID.
2. Start children with the native `subagent` tool, in assignment order, up
   to the supplied active reviewer limit. Use the assigned child name and
   inherit the current working directory.
3. Pass each child its assignment, the Reviewer instructions, the plan and
   manifest paths, the self-check command and its absolute output path.
   For example, `reviewer-2` writes `reviewer-2.json` in the supplied notes
   directory using its assigned group ID.
4. While groups remain unstarted, call `list_agents` before waiting. Count
   only your running reviewers against the limit. If slots are free, fill
   them with the next unstarted groups in order. Use `wait_agent` only when
   all slots are full or every group has started. Repeat this step after
   each wake-up or timeout while groups remain unstarted.
5. Track finished reviewers by name from their completion notices. Once
   every group has started, wait only for the outstanding reviewers and
   return a short completion message as soon as all have finished.

## Stay within the coordinator role

Read only the assignment file. Leave source inspection and note writing to
each Reviewer, and grading to the Reporter. Do not run shell commands, edit
files or use `send_message` for mid-run corrections. The runner checks the
completed notes.
