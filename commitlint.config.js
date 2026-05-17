module.exports = {
  extends: ["@commitlint/config-conventional"],
  rules: {
    "type-enum": [
      2,
      "always",
      [
        "feat",     // new feature
        "fix",      // bug fix
        "docs",     // documentation only
        "style",    // formatting, no logic change
        "refactor", // refactor without behavior change
        "perf",     // performance improvement
        "test",     // tests only
        "build",    // build system / dependencies
        "ci",       // CI configuration
        "chore",    // miscellaneous
        "revert",   // revert a previous commit
      ],
    ],
    "scope-enum": [
      2,
      "always",
      [
        "api",
        "retrieval",
        "ingestion",
        "synthesis",
        "cache",
        "observability",
        "frontend",
        "evals",
        "infra",
        "ci",
        "deps",
        "docs",
        "tests",
        "release",
      ],
    ],
    "subject-case": [2, "always", "lower-case"],
    "header-max-length": [2, "always", 100],
  },
};
