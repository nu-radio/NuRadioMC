<!--
Before opening, check (https://nu-radio.github.io/NuRadioMC/Introduction/pages/contributing.html):
- the PR targets `develop` and has at least one label (a component such as NuRadioMC / NuRadioReco / RNO-G plus a type such as Bug / New Feature / cleanup)
- new functions and classes have docstrings
- changelog.txt has a line under the current -dev version if users need to know about the change: major features (e.g. a new module), deprecations, removals, changed science results (no entry for refactoring, tests, CI, docs, or a fixed crash or NaN)
Once approved, wait at least 24 hours after the last change before merging, so others can still comment.
-->

<!-- Length follows complexity and risk. A small, low-risk PR stays lean: TL;DR, one evidence line plus "Not tested", the compatibility lines; drop Summary if the TL;DR says it all, and Evidence for an obvious fix (syntax error or similar). A complex or critical PR explains more and bolds (or starts with ❗) the few sentences a reviewer must not miss, at most three. -->

## TL;DR

<!-- Fragments fine. Link an issue only if a related one exists (Fixes #n), otherwise leave it out. Blast radius: the verdict of the backwards compatibility section below, or "✅ none". -->

- **Goal:** <!-- 1 sentence -->
- **Done:** <!-- max 2 sentences -->
- **Blast radius:** <!-- 1 sentence, starting with the worst of the API, Data and Results symbols below: API change, changed results or data, what users must do -->

## Summary

<!-- Detail beyond the TL;DR, without repeating it: context, the problem, how the fix works. Optional: a small diagram, diff sketch or call tree. -->

## Evidence

<!-- The test or check you ran and its result (drop this section for an obvious fix, e.g. a syntax error). If physics output changes (Veff, trigger rates, amplitudes, reference files): by how much, on which data or test. List what you did not test. -->

- 
- Not tested: 

## Backwards compatibility & downstream impact

<!-- Do user scripts, stored .nur/HDF5 files, detector descriptions and configs keep working and give the same answer after the merge? Keep one symbol per line. A change that fails silently (no error, wrong answer: results shift, older versions misread new files) also gets a "> [!WARNING]" alert below the list. -->

- **API:** ✅ unchanged / ➕ extended / ⚠️ breaking — 
- **Data:** ✅ unchanged / ➕ extended / ⚠️ changed — 
- **Results:** ✅ unchanged / ⚠️ changed — 
- **Migration:** <!-- what users do to adapt or keep the old behaviour; delete if nothing -->
