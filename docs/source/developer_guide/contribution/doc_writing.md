# Writing documentation

The documentation site is built with MkDocs Material from the Markdown files under `docs/source/`. This page explains where each kind of documentation lives, which template to start from, and what the build and the translation pipeline expect from a page.

## Where each kind of documentation lives

| Documentation | Location | Rendered on the site |
| --- | --- | --- |
| User guides, tutorials, developer guides | `docs/source/` | Yes |
| Triton operator reference | `vllm_ascend/ops/triton/docs/` | No. GitHub only. |
| TileLang operator reference | `vllm_ascend/ops/tilelang/docs/` | No. GitHub only. |
| Repository readme and contributor rules | `README.md` and `CONTRIBUTING.md` in the repository root, and `AGENTS.md` in the root and module directories | No |
| Release notes | `release_notes/` | No. The published notes are generated from it. |
| CI internals | `.github/TEST_README.md` | No |

The operator directories are outside the directory that MkDocs renders (`docs/source/`), so a document there is read on GitHub. Follow the page for [Triton operators](./triton_operators.md) or [TileLang operators](./contributing_tilelang_operators.md) for the operator documents.

## Start from a template

- **A model deployment tutorial**: copy [`Model-Deployment-Tutorial-Template.md`](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/_templates/Model-Deployment-Tutorial-Template.md). [`template-supplement.md`](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/_templates/template-supplement.md) explains each section with examples.
- **A feature guide**: copy [`feature_template.md`](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/_templates/feature_template.md). It marks which sections are required and shows the expected wording.

Keep the structure of the template. The optional [AI review](../../community/ai-review.md) checks a new tutorial or feature guide against its template and reports the missing sections.

## Rules for every page

- Write in English. The Chinese site is generated from it, see below.
- Put commands and code in fenced code blocks, and name the language after the opening fence.
- Use the version variables instead of writing a version number in a page. The variables are defined in the `extra` section of `mkdocs.yml` and substituted at build time, for example `{{ vllm_ascend_version }}`. The versions of the development branch are read from `requirements.txt`. [Version variables](https://github.com/vllm-project/vllm-ascend/blob/main/docs/README.md#version-variables) lists them.
- The site shows the date of the last change to each page. It is the Git author date of the English page, so a wording fix counts as an update.
- The docs link check runs on every pull request that changes a Markdown file under `docs/source/`. It validates the HTTP and HTTPS links of the rendered pages. It does not validate relative links or the anchors of remote links, so open those yourself.

## Chinese translation

The Chinese site is generated from the English pages. A workflow translates the changed paragraphs every three days and opens a pull request with the result. You do not translate anything yourself.

The translation works paragraph by paragraph. Each English paragraph is one translation unit, and a unit that has no translation yet is shown in English. Keep the following in mind when you edit a page:

- A changed paragraph is shown in English on the Chinese site until the next translation run.
- Do not reflow list items, block quotes, tables, or headings across lines. Their line breaks are part of the Markdown structure, and the translation is matched against the exact English text.
- In a table, the header rows form one unit and the data rows are not translated. Keep the data cells free of prose that needs a translation, and keep the pipes, empty cells, `^^`, and link targets unchanged in a translation.

## Site rendering features

### Multi-row table headers

Use the `pymdown_multimd_table` Markdown extension for grouped table headers instead of writing an HTML table. Put every header row before the separator:

```markdown
| Model | Graph Mode || CP ||
| ^^ | Eager | Full | PCP | DCP |
| --- | --- | --- | --- | --- |
| Example | ✅ | ✅ | ❌ | ✅ |
```

Consecutive pipes (`||`) extend the preceding cell across columns. A `^^` cell merges with the cell above it, including in the header. Use a space (`| |`) for an ordinary empty cell. Removing that space changes the structure of the table.

Inside a content tab, indent every table row by four spaces. These extensions render on the documentation site, but the Markdown preview of GitHub does not support the merged cells.

### Fullscreen tables

A table that overflows horizontally has a fullscreen action. In fullscreen view, the table header stays visible while the page scrolls vertically, and the first column stays visible while it scrolls horizontally. A table without a header does not freeze its first row. First-column cells that span several rows are supported, including `rowspan="0"`, which extends to the end of the row group.

If the first column of a table gives no useful context, turn off its horizontal freezing with `data-table-sticky-column="false"`. For a Markdown table, wrap the table as shown below:

```markdown
<div markdown="1" data-table-sticky-column="false">

| Quantity | Price |
| --- | --- |
| 10 | 100 |

</div>
```

For an HTML table, add the attribute to the `<table>` element directly. The setting only affects the first column in fullscreen view.

## Preview your changes

Follow the [documentation build instructions](https://github.com/vllm-project/vllm-ascend/blob/main/docs/README.md) to serve the English and the Chinese site locally:

```bash
python3 -m pip install -r docs/requirements-docs.txt
# English site with live reload.
make -f docs/Makefile serve
# Chinese site.
make -f docs/Makefile serve-zh
```

A page that is not listed in the navigation of `mkdocs.yml` is not reachable from the menu. When you add a page, add it to the `Contribution` section of the navigation.
