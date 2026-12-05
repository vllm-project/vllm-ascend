# L2 Model Tutorial Domain Checklist

- `L2-model-tutorial#template-compliance`: Apply the model tutorial evaluator on
  every changed document under `docs/source/tutorials/models/`, except
  navigation pages such as `index.md`, which have no chapter or parameter
  requirements. Read
  `upstream/model-tutorials-evaluator/SKILL.md`, its
  `upstream/model-tutorials-evaluator/references/模板符合度检查清单.md`, and the
  templates it names
  (`upstream/templates/Model-Deployment-Tutorial-Template.md`,
  `upstream/templates/template-supplement.md`,
  `upstream/templates/vllm_ascend_params_summary.md`). Check the 14 required
  chapters and the 2 conditional optional chapters (3.2 multi-node communication,
  5.3 special deployment mode), the parameter constraints from
  `vllm_ascend_params_summary.md`, and the Sphinx/MkDocs syntax constraints. Cite
  the missing or malformed chapter at the changed line and map upstream F to
  `MUST-FIX`, S to `SHOULD-FIX`, and N or H to `NIT`. Report only template
  structure, parameter and syntax issues here; other technical correctness, plus
  spelling, links, terminology and readability, belong to the doc-quality domain
  and must not be repeated.
