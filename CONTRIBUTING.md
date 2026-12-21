# Contributing

Open Model Lab welcomes focused issues, reproducible experiments, documentation improvements, and narrowly scoped implementation changes.

## Before proposing a change

- Check the roadmap and existing issues.
- State the systems question or user problem.
- For performance claims, include the model, revision, hardware, software versions, workload, commands, and raw measurements.
- Separate measured facts from hypotheses and interpretations. Follow the [work split](./docs/WORK_SPLIT.md), pre-register paired A/B controls and use the [experiment log](./docs/EXPERIMENTS.md) for each handoff. Publish only sanitized, rights-cleared raw measurements and exact reproduction instructions. Never publish hypothetical benchmark or training results as actual measurements.
- Do not commit model weights, datasets without redistribution rights, credentials, personal data, or generated secrets.

## Development checks

```bash
npm install
npm run lint
npm run build
```

Additional service-specific checks will be documented as those services are introduced.

## Pull requests

Keep pull requests small enough to review. Describe the baseline, change, validation, trade-offs, and any result that did not match the original hypothesis.
