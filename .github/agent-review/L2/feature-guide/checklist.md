# L2 Feature Guide Domain Checklist

- `L2-feature-guide#template-compliance`: Apply the feature guide evaluator on
  every changed document under `docs/source/user_guide/feature_guide/`, except
  navigation pages such as `index.md`, which have no chapter requirements. Read
  `upstream/feature-guide-evaluator/SKILL.md`, its
  `upstream/feature-guide-evaluator/references/模板符合度检查清单.md`, and the
  template `upstream/templates/feature_template_unified.md`. Check the 7 required chapters and
  the 4 optional chapters (工作原理, 环境准备, 调优建议, 常见问题), and evaluate the
  correctness dimension only. Cite the missing or malformed chapter at the changed
  line and map upstream F to `MUST-FIX`, S to `SHOULD-FIX`, and N or H to `NIT`.
  Report only template structure and parameter issues here; general documentation
  quality (spelling, links, terminology, readability) belongs to the doc-quality
  domain and must not be repeated.
