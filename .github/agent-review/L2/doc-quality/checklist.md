# L2 Documentation Quality Domain Checklist

- `L2-doc-quality#upstream-rule`: Review changed documentation against the
  pinned `ascend-ci/doc-quality` standards in the adjacent `upstream/` directory.
  Start with `upstream/common/h2_registry.json`. Read each applicable dimension's
  `SKILL.md` and follow its registered rule files, scope and exemptions. In an
  English finding, identify the upstream topic and clause and explain the
  consequence at the changed line. Map upstream F to `MUST-FIX`, S to
  `SHOULD-FIX`, and N or H to `NIT`.

- `L2-doc-quality#model-tutorial-template`: For a changed document under
  `docs/source/tutorials/models/`, apply the model tutorial evaluator at
  `upstream/skills/模型教程/model-tutorials-evaluator/SKILL.md`. Read its
  `references/模板符合度检查清单.md` and the three templates it names
  (`../templates/Model-Deployment-Tutorial-Template.md`,
  `../templates/template-supplement.md`,
  `../templates/vllm_ascend_params_summary.md`). Check the 14 required chapters and
  the 2 conditional optional chapters (3.2 multi-node communication, 5.3 special
  deployment mode), the parameter constraints from
  `vllm_ascend_params_summary.md`, and the Sphinx/MkDocs syntax constraints. Cite
  the missing or malformed chapter at the changed line and map severity with the
  upstream mapping.

- `L2-doc-quality#feature-guide-template`: For a changed document under
  `docs/source/user_guide/feature_guide/`, apply the feature guide evaluator at
  `upstream/skills/特性指南（推理）/feature-guide-evaluator/SKILL.md`. Read its
  `references/模板符合度检查清单.md` and the template
  `../templates/feature_template_unified.md`. Check the 7 required chapters and the
  4 optional chapters (工作原理, 环境准备, 调优建议, 常见问题), and evaluate the
  correctness dimension only. Cite the missing or malformed chapter at the changed
  line and map severity with the upstream mapping.

For Chinese `.po` files, review changed entries that have a nonempty translation
(`msgstr`). Read each multiline string in full and compare the translation with
the English source (`msgid`). Check that it preserves the meaning, placeholders
and markup. Skip the catalog header and obsolete entries.

If the author says they withdrew a documentation change, check the current PR
diff against the original finding. You can verify the withdrawal without the
upstream rules. If the change was reverted and the issue is gone, mark the
original finding `resolved` and say what was withdrawn. If the text moved and
the issue persists, keep the finding `open` and cite its new location.
