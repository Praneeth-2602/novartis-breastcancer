# Novartis Breast Cancer Progression — project instructions

## Commit rule

Before every `git commit`: verify the active `gh` account is `Praneeth-2602`, not another account (e.g. `praneeth-tg`).

```bash
gh auth status
```

Confirm the line `Active account: true` appears under the `Praneeth-2602` block. If a different account is active, switch before committing:

```bash
gh auth logout        # remove the wrong account (or use gh auth switch if available)
gh auth login         # log in as Praneeth-2602 and make it active
```

Only proceed with `git commit` once `gh auth status` shows `Praneeth-2602` as active.

Do NOT append `Co-Authored-By: Claude Code <noreply@anthropic.com>` (or any AI attribution line) to git commit messages.
