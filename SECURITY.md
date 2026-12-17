# Security

## Secrets

`ANTHROPIC_API_KEY` and `ASKDOCS_WEBHOOK_SECRET` come from the environment. Never commit one or paste one into an issue. The job queue database (`data/jobs.sqlite`) is git ignored.

## Reporting a problem

Report security problems privately through a [GitHub security advisory](https://github.com/vali-mohammadi/askdocs/security/advisories/new). If that is not available to you, open an issue that says you have a security report, without the details, and you will be contacted.

## Scope

This is a reference implementation and an evaluation, not a hardened service. The webhook was tested with signed requests built for the tests, not with a live GitHub repository. See "Known gaps" in the README.
