## Description

<!-- In your own words: what changed and why, and what the reviewer should look at first. Link the Linear issue if there is one. -->

## Details

<!-- Optional: a longer description, e.g. per image. Mark AI-written text, e.g. "From AI:". -->

## Checks

<!-- Tick only what you did. Leave a check whose condition doesn't hold unticked, without comment; explain any other unticked check in the Description. The AI review and reading checks can't be skipped. -->

- [ ] If an AI session made the change: an AI review was run in that session
- [ ] An AI review was run in a fresh session or a subagent
- [ ] I read every changed line
- [ ] If docs changed: with this branch checked out next to [sc-docusaurus](https://github.com/SpareCores/sc-docusaurus), ran `npm run build`, `npm run check-links`, and `npm run serve` there, checked the build's warnings for the changed images, then opened every changed page and checked its links, anchors, glossary tooltips, and Navigator chart embeds
- [ ] If a claim in the docs isn't in the code (e.g. a maintainer's answer or production data): the Description or Details name its source
- [ ] If the docs use a new common term: it's added to `glossary.yaml` in an sc-docusaurus PR, linked in the Description
- [ ] If an image's code changed: built the image locally, ran it as its README says, and checked its output and exit code
- [ ] If an image's code changed: its docs are updated
- [ ] If an image's behavior changed, or history was cut from its docs: its `CHANGELOG.md` is updated
