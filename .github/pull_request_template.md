# Summary

<!-- In your own words: what this PR changes, and what the reviewer should focus on. -->

# Details

<!-- Optional: a longer description, e.g. an AI-generated overview. Mark AI-generated text, e.g. "From AI:". -->

# Checks

<!--
Tick only what was done. Leave a check that starts with "If …" unticked when its
condition doesn't hold. Where a line lists options below it, tick the ones you did.
Explain any other unticked check in the description.
The AI review and reading checks can't be skipped: without them, the PR isn't ready for review.
-->

AI review:

- [ ] If an AI session implemented the change: ran an AI review in that session
- [ ] Ran an AI review in a fresh session or a subagent, without the implementing session's context
- [ ] Read every changed line myself

Manual testing:

- If an image's code or build changed, tested it with:
  - [ ] unit tests
  - [ ] a manual run on a local machine
  - [ ] a manual run on a cloud server
  - [ ] a small-scale cloud deployment on a few server types
- [ ] If a benchmark image's code or build changed: compared its results with the published `main` image on the same servers, and put the comparison (or a link to it) in the description, showing whether the scores stay comparable with earlier measurements

Downstream:

- [ ] If sc-inspector, k8s-inspector or sc-infra need a change (e.g. a new or renamed image, new arguments, new image digests): named it in the description, with the follow-up PR or ticket

Documentation:

- If an image's behavior, usage or results changed, its docs (`README.md`, `docs/`):
  - [ ] are updated in this PR
  - [ ] are left to a linked ticket (e.g. for the technical writer), which also names the sparecores.com articles to update
- [ ] If docs changed: checked the changed pages on a locally built docs site, including their links, glossary tooltips and Navigator chart embeds
- [ ] If the docs use a new common term: added it to `glossary.yaml` in an sc-docusaurus PR, linked in the description
- [ ] If the docs add, change or remove a fact that this PR's code changes don't show: listed it in the description as was / now / source (a code line, a run's output or a maintainer's answer)
- [ ] If the change is a product change (see `.agents/changelog.md`): updated `CHANGELOG.md` following `.agents/changelog.md`
- [ ] If the design of an image with its own `CHANGELOG.md` changed: added the change or experiment there
