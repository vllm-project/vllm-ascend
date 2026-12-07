# L2 Feature Guide Domain Checklist

- `L2-feature-guide#template-compliance`: Apply the feature guide evaluator on
  every changed document under `docs/source/user_guide/feature_guide/`, except
  navigation pages such as `index.md`. Read
  `upstream/feature-guide-evaluator/SKILL.md`, its
  `upstream/feature-guide-evaluator/references/模板符合度检查清单.md`, and
  `upstream/templates/feature_template_unified.md`.

  Walk every numbered item below exactly once and report each failure
  separately. A passing item never exempts the next item, and a finding on one
  section does not excuse skipping the rest. Cite the changed line, and map
  upstream F to `MUST-FIX`, S to `SHOULD-FIX`, N or H to `NIT`.

  **Structure**

  1. Required H2 containers exist: Feature Introduction, Feature Usage,
     Configuration Parameters.
  2. Required H3 sections exist: Constraints and Limitations, Usage Example,
     Verify the Feature, plus Use Cases when more than one scenario exists.
     Report every missing section, not only the first.

  **Feature Introduction**

  3. States what the feature is and what it does.
  4. Gives a quantified benefit (N%, ms, QPS). Fail on a qualitative statement
     such as "improves performance" or "enhances the experience".
  5. States the version capability (supported since vLLM-Ascend x.x.x) and every
     minimum dependency version. Fail when absent, even if the feature
     description is otherwise clear.

  **Use Cases**

  6. When more than one scenario exists, a table with Scenario / Sub-mode or
     Strategy / Applicable Conditions is required, plus explicit boundaries.
     Fail on a plain bullet list.

  **Constraints and Limitations**

  7. Covers hardware, deployment mode, engine, model scope, feature exclusivity
     and software dependencies.

  **Usage Example**

  8. Step-by-step: numbered steps, every command present, no skipped `cd`.
  9. Uses a placeholder or a documented path. Fail on a hard-coded `/mnt/...`.
  10. Ends with an expected output (log keyword or HTTP response). A command
      without an expected output is a Fail, not a Pass.

  **Verify the Feature**

  11. Provides a verification command AND a success signal (HTTP 200, log
      keyword, or a field in the response).

  **Configuration Parameters**

  12. The table has Parameter / Type / Default / Required / Value Range /
      Description. Fail when Required or Value Range is missing.
  13. Parameter names match the code. Fail when a parameter name in the document
      does not match the corresponding key in the code. CLI kebab-case and
      Python snake_case forms of the same key are equivalent and must not be
      reported.

  **Optional sections (presence optional, content mandatory)**

  14. How It Works, when present, contains a flow diagram (Mermaid or ASCII)
      followed by numbered step explanations. Report prose-only content as
      `SHOULD-FIX`, not a failure.
  15. Environment Setup, when present, should give cross-reference links and
      dependency installation commands. Treat a single sentence with no link as
      a `NIT`, not a failure.
  16. Tuning Advice, when present, must name the test hardware (A2/A3/950DT) if
      it reports performance data. Fail when numbers appear without the
      hardware.
  17. FAQ, when present, gives Problem, Cause and Resolution per entry and links
      the public FAQ page. Fail when any element is missing.

  Report only template structure issues here; technical correctness, spelling,
  links, terminology and readability belong to the doc-quality domain and must
  not be repeated.
