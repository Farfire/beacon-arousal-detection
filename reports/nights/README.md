# The nightly loop

Three agents, all Claude Opus 5.6, one file per night: `reports/nights/YYYY-MM-DD.md`, where the date is the day of the 01:00 run.

| Time (Paris) | Agent | Writes in the night's file |
|---|---|---|
| 23:30 | Strategist | **Goal:** what limits us, tonight's one or two targets, how each is checked |
| 01:00 | Night researcher | **Work:** what was done for each target, with links and job numbers |
| 08:00 | Verifier | **Verdict:** each target reached, partly or not, recomputed from the files |

The next strategist starts from the last verdict. The strategist also keeps [EXPERIMENT_AUDIT.md](EXPERIMENT_AUDIT.md), the critical review of everything tried since the start.

## Shape of a night's file

```markdown
# Night of YYYY-MM-DD

## Goal (strategist, HH:MM)
**Where we stand:** rank, best public F1, best local mix (V1, LONO F1, LONO AP).
**What limits us now:** one or two sentences, with the evidence.
| # | Target | Why (expected gain, source) | Reached when (file, number, command) |
|---|---|---|---|
**GPU queue for the night and the day after:** ordered list, at least 20 hours of work.
**Uploads:** up to 5, each with the question it answers.
**If blocked:** the fallback.

## Work (night researcher, HH:MM)
| # | What was done | Evidence |
|---|---|---|

## Verdict (verifier, HH:MM)
| # | Reached, partly, not reached, or still running | Checked how |
|---|---|---|
**Score before and after:** V1, LONO, Kaggle, rank.
**For the next strategist:** what to correct first.
```

A target is about the work and an honest test ("Approach N scored with 5 seeds against the reference"), never "the score must rise": a clean negative result reaches its target. Nobody edits another agent's section.
