---
name: nuradio-pr
description: "Use when writing or editing a NuRadio pull request title or description."
---

# Writing a NuRadio PR

Before opening, the checks in the comment at the top of `pull_request_template.md` hold: base `develop`, docstrings for new functions and classes, and a `changelog.txt` line under the current `-dev` version only where `AGENTS.md` (Contributing) asks for one (new features, bug fixes that change physics output).

**Title:** imperative. For a bug fix, name the bug, not the solution (`Fix wrong amplitude units after trace resampling`); otherwise name the effect a user sees.

**Labels:** at least one. Pick from `gh label list`: a component (`NuRadioMC`, `NuRadioReco`, `RNO-G`, `Detector`, ...) plus a type (`Bug`, `New Feature`, `cleanup`, `Documentation/CI/Examples`).

**Body:** fill in the sections of `pull_request_template.md` and drop its HTML comments. After the sections, optionally: merge order, related PRs, follow-ups. Use the terms of `GLOSSARY.md`. Every claim is something verified; anything else is left out.

**Length:** scale the body to the PR's complexity and risk.

- **Lean** for a small, low-risk change (typo, docs, a local fix that changes no results): the TL;DR, one Evidence bullet plus the "Not tested" line, the compatibility lines in a few words each. Drop the Summary section when the TL;DR already says it, and the Evidence section when the fix is obvious without a check (a syntax error, a typo or similar).
- **Long** for a complex change (several modules, a new concept, a reworked core path) or a critical one (any ⚠️ line, a silent change): Summary and Evidence in full. Mark the few sentences a reviewer must not miss (a changed result, a required migration step, a decision the reviewer must confirm): bold the sentence, or start its line with ❗. Mark at most three, so they stand out.

## TL;DR

Three bullets, fragments fine, each within the template's sentence limit. **Goal** is what the PR is for, not how; **Done** is the change itself (new option, fixed bug, changed default); **Blast radius** condenses the backwards compatibility section and starts with the worst of the API, Data and Results symbols (`✅ none` when all three are unchanged). Link an issue there only if a related one exists (`Fixes #n`), so it survives a dropped Summary; otherwise mention none (no placeholder, no "no related issue").

## Summary

The detail behind the TL;DR, without repeating it: the context, the problem and how the fix works, in the reader's terms (the quantity or behaviour a user sees). Add a visual only when it is clearer than the sentence, and keep it small: pseudocode for logic, a call tree for control flow, a `diff` sketch for what changes in an existing shape, a file tree for a new layout.

## Evidence

The exact command or test and its outcome; skip the section for an obvious fix that needs no check (a syntax error or similar). Strongest is a check that fails without the change and passes with it. When physics output changes (Veff, trigger rates, amplitudes, reference files), quantify by how much and on which data or test (see the `nuradio-tests` skill). A pure refactor shows unchanged output, e.g. the fixed-seed reference tests passing. List what was not exercised (other detectors, configurations, Python versions) so the reviewer knows where to look.

## Backwards compatibility & downstream impact

Does code, data or analysis outside the repo (user scripts, `.nur`/HDF5 files, detector descriptions, configs) keep working and keep giving the same answer after the merge?

- **API:** public functions, classes, signatures, defaults, module `begin`/`run` arguments. `extended` means old code keeps working; `breaking` names what callers must change (prefer deprecating, see `AGENTS.md`).
- **Data:** `.nur` and HDF5 output, detector JSON, YAML configs. Inputs that loaded before and now fail (or the reverse); outputs older versions can no longer read.
- **Results:** whether unchanged code on unchanged input now gives different numbers or trigger decisions, for which settings, by how much. A silent change in results deserves the most attention: it raises no error downstream.
- **Migration:** the concrete step for affected users (rename a call, set an option to restore the old behaviour, regenerate a file).

Mark each line with the template's symbol (✅ unchanged, ➕ extended, ⚠️ breaking or changed) so the verdict reads at a glance. Every silent change (no error, wrong answer: results shift, older versions misread new files) also gets a GitHub alert below the list, stating what goes wrong, for whom, and how you checked:

```markdown
> [!WARNING]
> NuRadioReco versions before this PR read triggers in new `.nur` files without an error but with default values (`has_triggered()` returns `False`).
```
