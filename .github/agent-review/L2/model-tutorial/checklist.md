# L2 Model Tutorial Domain Checklist

- `L2-model-tutorial#template-compliance`: Apply the model tutorial evaluator on
  every changed document under `docs/source/tutorials/models/`, except
  navigation pages such as `index.md`. Read
  `upstream/model-tutorials-evaluator/SKILL.md`, its
  `upstream/model-tutorials-evaluator/references/模板符合度检查清单.md`, and
  `upstream/templates/Model-Deployment-Tutorial-Template.md`,
  `upstream/templates/template-supplement.md`,
  `upstream/templates/vllm_ascend_params_summary.md`.

  Walk every numbered item below exactly once and report each one that fails.
  A passing item never exempts the next item, and a finding on one chapter does
  not excuse skipping the rest. Cite the changed line, and map upstream F to
  `MUST-FIX`, S to `SHOULD-FIX`, N or H to `NIT`.

  **Structure**

  1. H1 is `# <Model Name>`, with `(Experimental)` appended for 0day/POC models.
  2. Chapters 1-10 exist in order, except 3.2 (multi-node communication), 5.2
     (multi-node online deployment) and 5.3 (special deployment mode), which are
     required only when the model supports them. Report every missing chapter,
     not only the first.
  3. Required H3s exist: 3.1, 4.1, 4.2, 5.1, 7.1, 7.2, 9.1, 9.2, plus 5.2 when
     the model supports multi-node deployment.

  **Introduction (ch.1)**

  4. States the vLLM-Ascend version used and the model support status. Fail when
     either the version string or the model support status is absent.
  5. A 0day/POC model is explicitly labelled as such.

  **Weights (3.1)**

  6. Contains both a Hugging Face and a ModelScope download link.
  7. Contains a path note telling the reader to record the local path and replace
     `<YOUR_MODEL_PATH>`. Fail when the note is absent, even if both links exist.

  **Install, deploy, verify, evaluate (ch.4-6, ch.8)**

  8. A command alone does NOT satisfy an echo requirement. For each of 4.1 and 6
     that exists in the document, a verification command AND a sample output
     block are required. Chapter 5 does not have to repeat a startup echo,
     because chapter 6 already verifies the running service. An optional chapter
     that is absent is governed by item 2, not by this item. Report every
     missing echo as its own finding.
  9. The model path argument in 5.1 and 5.2 uses `<YOUR_MODEL_PATH>`, never a
     hard-coded absolute path.
  10. Multi-hardware sections use MkDocs `=== "label"` tabs, newest hardware
      first. Fail when Sphinx `::::{tab-item}` blocks are mixed in.

  **Parameters**

  11. Check every flag in every serve command against
      `vllm_ascend_params_summary.md` and the pinned vLLM source. Fail on an
      out-of-range value or an unknown enum, and quote the violated bound.

  **Anchors and syntax**

  12. Fail when an internal cross-reference (`[text](#anchor)`) points to a
      heading in the same document that has no explicit `{: #... }` anchor.
  13. Only MkDocs syntax appears: `{{ vllm_ascend_version }}`, `!!! note`,
      `=== "..."`. Fail on `|vllm_ascend_version|`, `:::{note}` or
      `::::{tab-item}`.

  **FAQ (ch.10)**

  14. Fail when chapter 10 is not titled FAQ, does not link the public FAQs
      page, or has an entry without symptom, cause or resolution.

  **Performance data**

  15. Performance result data must NOT appear in chapter 8 (performance
      evaluation) or chapter 9 (performance tuning). Any throughput, latency,
      TTFT, QPS or speedup figure in those two chapters is a `MUST-FIX`, however
      it is presented, including inside commands or output samples. Chapter 7
      (accuracy evaluation) is not covered by this rule. These two chapters
      document how to run the measurement, not its result; never ask for a
      benchmark value.

  Report only template structure, parameter and syntax issues here; technical
  correctness, spelling, links, terminology and readability belong to the
  doc-quality domain and must not be repeated.
