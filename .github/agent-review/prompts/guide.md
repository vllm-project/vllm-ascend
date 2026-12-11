<!-- ai-review-guide -->
> [!NOTE]
> **AI Review started** for @{author} (enabled by `{actor}`) · [View run]({run_url})

<details>
<summary>How to use AI Review</summary>

**Quick workflow**

1. **Round 1 runs automatically** and posts each finding as an inline thread.
2. **Push fixes or reply in a thread** if you disagree or want to add context.
3. **Comment `/ai-review`** to run the next round (pushing commits alone won't trigger a review).

**Commands**

| Command | What it does | Who |
| --- | --- | --- |
| `/ai-review` *(optional `<focus>`)* | **Run the next round.** `<focus>` is optional — add a note to focus on a file or question (e.g. `/ai-review check error handling`). | Author / Allowlist |
| `/ai-review-waive <ID> <reason>` | **Waive open finding(s)** (use `all` for all); **reason is required** (e.g. `/ai-review-waive F001 intentional`). | Author / Allowlist |
| `/ai-review-restart` *(optional `<focus>`)* | **Start over from Round 1**, ignoring prior rounds. | Allowlist only |
| `/ai-review-clean` | **Delete all AI review comments** and reset state on this PR. | Allowlist only |

- **Allowlist:** See [allowlisted operators]({allowlist_url}).
- **Round quota:** Re-applying `ai-review` resets the quota without running a new round.
- **Sequential commands:** Wait for an in-progress command or review round to finish before issuing the next command.

</details>
