<!--
Before opening, check (https://nu-radio.github.io/NuRadioMC/Introduction/pages/contributing.html):
- the PR targets `develop` and has at least one label (a component such as NuRadioMC / NuRadioReco / RNO-G plus a type such as Bug / New Feature / cleanup)
- new functions and classes have docstrings
- changelog.txt has a line under the current -dev version only if the PR deprecates or removes something, or changes science results (no entry for refactoring, tests, CI, docs, or a fixed crash or NaN)
- the description has the right form, short or full (next comment)
Once approved, wait at least 24 hours after the last change before merging, so others can still comment.
-->

<!-- SHORT or FULL? Short if both are true, else full (a one-line change can need the full form):
1. API, data and results stay the same. (Something that crashed or gave NaN may work now.)
2. The diff alone shows a reviewer that the change is right.

SHORT: write 1 to 3 sentences here and delete everything below: what was wrong or missing, what the PR changes, and only what a reviewer needs and cannot see in the diff (e.g. an important case you did not test, Fixes #n). A description without sections states that API, data and results are unchanged.

FULL: fill in the sections below. Drop Summary if the TL;DR says it all. In a complex or critical PR, bold (or start with ❗) the few sentences a reviewer must not miss, at most three. -->

## TL;DR

<!-- Fragments fine. Link an issue only if a related one exists (Fixes #n), otherwise leave it out. Blast radius: the verdict of the backwards compatibility section below, or "✅ none". -->

- **Goal:** <!-- 1 sentence -->
- **Done:** <!-- max 2 sentences -->
- **Blast radius:** <!-- 1 sentence, starting with the worst of the API, Data and Results symbols below: API change, changed results or data, what users must do -->

## Summary

<!-- Detail beyond the TL;DR, without repeating it: context, the problem, how the fix works. Optional: a small diagram, diff sketch or call tree. -->

## Evidence

<!-- The test or check you ran and its result. If physics output changes (Veff, trigger rates, amplitudes, reference files): by how much, on which data or test. List what the change could break and you did not test. -->

- 
- Not tested: 

## Backwards compatibility & downstream impact

<!-- Do user scripts, stored .nur/HDF5 files, detector descriptions and configs keep working and give the same answer after the merge? Keep one symbol per line. A change that fails silently (no error, wrong answer: results shift, older versions misread new files) also gets a "> [!WARNING]" alert below the list. -->

- **API:** ✅ unchanged / ➕ extended / ⚠️ breaking — 
- **Data:** ✅ unchanged / ➕ extended / ⚠️ changed — 
- **Results:** ✅ unchanged / ⚠️ changed — 
- **Migration:** <!-- what users do to adapt or keep the old behaviour; delete if nothing -->
