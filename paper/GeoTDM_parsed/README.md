# GeoTDM paper, parsed

Machine-readable rendition of `paper/GeoTDM.pdf` (Geometric Trajectory Diffusion Models, Han et al., Stanford University), produced locally with MinerU. Read `GeoTDM.md` instead of the PDF.

| File | Contents |
|---|---|
| `GeoTDM.md` | Full paper as Markdown, 29 pages, all sections and appendices |
| `images/` | The 10 figures, exported as PNG and linked from the Markdown |
| `blocks_pages_1-10.json`, `blocks_pages_11-29.json` | MinerU's structured block data: per-page layout, block types, and coordinates |

## Details

<details>
<summary>How it was produced</summary>

Parsed entirely on this machine; the PDF was never uploaded. MinerU 4.4.6 runs from `./.mineru`, a `uv` virtual environment separate from the project's `.venv`.

Reproduction from the repository root:

```bash
.mineru/bin/mineru server start
.mineru/bin/mineru parse paper/GeoTDM.pdf --pages all --tier standard \
  --limit 2000000 --wait 600 -o paper/GeoTDM_parsed/GeoTDM.md
```

One-time setup, if `./.mineru` is absent:

```bash
uv python install 3.12
uv venv .mineru --python 3.12
uv pip install --python .mineru "mineru>=4.0,<5"
.mineru/bin/mineru-kit models download --tier standard -s modelscope
.mineru/bin/mineru config set "parse_server.local.mode" "managed"
```

</details>

<details>
<summary>Content notes</summary>

- Quality tier: `standard` (layout analysis plus the MinerU 2.5 Pro vision model), the highest tier available locally.
- Mathematics is preserved as LaTeX in `$...$` and `$$...$$`, with 136 display-equation delimiters and equation tags such as `\tag{4}` retained.
- The experiment tables are Markdown tables, 47 table rows in total.
- Each figure carries an HTML comment with its MinerU locator, for example `<!-- locator: doc:cd17681/tier:standard/page:2/block:1 -->`. Pass a locator to `.mineru/bin/mineru read` to re-fetch that block or its image.
- Document identity: `short_id` `cd17681`, SHA-256 `cd17681726d0a392dffdd7a2dbe29e4a93b67f1744197308faea976dcca43b58`.

</details>
