# Notes for Claude

## Posts (dev.to)

The articles are published on dev.to as **https://dev.to/badjessab**, in a
series titled "Rebuilding the AI Stack by Hand: ...".

The root `README.md` has a **Posts** table (under the roadmap) with one row
per sprint whose code is done or in progress. Its Post column holds exactly
one of two things:

- the dev.to link to the article, e.g.
  `[A Scalar Autograd Engine](https://dev.to/badjessab/rebuilding-the-ai-stack-by-hand-a-scalar-autograd-engine-1b51)`
- `pending`

Nothing else goes there: no "draft", no outline links. If a sprint has
several articles, list them in the same cell (Sprint 01 has Part 1 and
Part 2).

The roadmap table's **Status** column is about the sprint's code only
(✅ done · 🟡 in progress · ▶️ next · ⬜ not started), never about the post.

To find newly published articles, list them from dev.to's public API and
match the titles to sprints:

```bash
curl -s "https://dev.to/api/articles?username=badjessab&per_page=100" \
  | python3 -c "import json,sys; [print(a['published_at'][:10], a['url'], '|', a['title']) for a in json.load(sys.stdin)]"
```

Published as of 2026-12-01:

| Sprint | Article |
|--------|---------|
| 01 | https://dev.to/badjessab/rebuilding-the-ai-stack-by-hand-part-1-building-a-bpe-tokenizer-48m2 |
| 01 (Part 2) | https://dev.to/badjessab/rebuilding-the-ai-stack-by-hand-part-2-optimizing-the-tokenizer-lim |
| 02 | https://dev.to/badjessab/rebuilding-the-ai-stack-by-hand-a-scalar-autograd-engine-1b51 |

Each sprint's draft lives in its own `POST.md`.
