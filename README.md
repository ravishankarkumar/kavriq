# KAVRIQ

Kavriq is an independent, video-first publication covering technology, AI and careers.

## Publishing on the editorial site

Add a Markdown or MDX file under `src/content/editorial/`. The filename becomes the slug at `/stories/<slug>/`. Use a unique slug and preserve it after publishing.

```yaml
---
title: "Story title"
description: "A short summary for listings and search."
category: conversations # perspectives, conversations, or explainers
format: full-podcast # article, solo-video, full-podcast, podcast-highlight, or short
status: draft # draft, published, or archived
approved: false
pubDatetime: 2026-12-11T18:00:00+05:30
author: Ravi Shankar
videoId: InCzZtvSp1A
duration: "1:47:16"
thumbnail: ../../assets/editorial/dibakar-sen.webp
guest:
  name: Dibakar Sen
  role: Software Architect at Twilio
---
```

- For a video, use the 11-character YouTube ID from the watch link. Store an approved thumbnail under `src/assets/editorial/` and reference it with a path relative to the Markdown file.
- For a podcast or interview, use `conversations` and include the guest’s name and role. Add show notes or a transcript below the frontmatter when available.
- For a written story, omit `videoId` and `duration`, then write the article below the frontmatter. An article with a video uses both.
- For a conversation highlight or short, set `parentEpisode` to the full podcast’s slug. Extracts are discoverable only when their parent is also public.
- Set `status: published` and `approved: true` after verifying the source and approving its inclusion. Future-dated stories become eligible on the first build after their publication time.
- Select the homepage feature and highlights by slug in `src/data/editorial-selection.ts`. Add a legacy article to the allowlist there only after editorial approval. See [the catalogue audit](EDITORIAL_AUDIT.md).
- Run `npm run lint` and `npm run build`, then preview the homepage, category and story URL.

Editorial components live in `src/components/editorial/` and use `EditorialLayout.astro`. Editorial feeds draw from the new collection and the explicitly selected published pieces in `src/data/editorial.ts`. Those selected pieces reuse their existing source and keep the original canonical URLs. The older technical routes continue to use their legacy layouts, navigation and search. The technical archive information below is retained for maintainers.

## Technical archive

KAVRIQ is a deep-dive resource for AI internals, transformers, inference, embeddings, and modern AI systems.

Built by [Ravi Shankar Kumar](https://www.linkedin.com/in/ravi-shankar-a725b0225/), AI Engineer at Salesforce.

---

## What This Is

A technical blog and structured learning resource for AI and ML engineers. The goal is to be the single best resource for understanding how modern AI systems actually work — from the mathematics up through production infrastructure.

Content is written manually, from first principles, with no hand-waving. Code samples default to Python so the material can go deeper without splitting attention across languages.

---

## Published Blog Posts

Eight articles published so far, covering core LLM internals:

- **Understanding Tokenizers in AI** — BPE, WordPiece, SentencePiece, Unigram; how ChatGPT, Grok, and Gemini tokenize text; why tokenization affects cost, performance, and multilingual quality
- **Why Embeddings Matter** — what embeddings are, how they work in LLMs, historical evolution from Word2Vec to contextual embeddings, applications in RAG and semantic search
- **What LLMs Do at Inference** — the full inference pipeline: tokenization → embeddings → prefill → KV cache → autoregressive decode → decoding strategies; FlashAttention, quantization, speculative decoding
- **KV Cache Explained** — deep dive into the key-value cache mechanism, memory implications, quantization and compression, MQA/GQA variants
- **Transformers in AI** — the architecture from first principles: attention, positional encoding, encoder/decoder variants, BERT vs GPT vs T5, 2025 efficiency improvements
- **Top-k vs Nucleus Sampling** — how LLMs choose the next token; greedy vs beam search vs top-k vs top-p; empirical comparison and when to use each
- **GPU vs TPU** — hardware comparison for AI workloads; architecture differences, pros/cons, real-world use cases
- **Why RAG Exists** — the problems RAG solves (hallucination, knowledge cutoff, domain specificity); how retrieval-augmented generation works

---

## Content Series

### [Mathematics & Machine Learning](/ml-essentials)
A complete curriculum covering all the math needed for ML (linear algebra, calculus, probability, information theory) and machine learning itself (classical algorithms, neural networks, transformers, diffusion models, RL). 22 modules, each with a hands-on project. Living roadmap — articles published one by one.

### [AI Engineering in Practice](/ai-engineering)
The engineering discipline of building, deploying, and operating AI systems. Covers GPU/CUDA, distributed training, data pipelines, vector databases, RAG, LLM APIs, MLOps, model serving, and AI safety/ethics. 19 modules across 5 parts. Living roadmap.

### [Agentic AI](/agentic-ai)
A complete guide to building autonomous AI agents — from agent architecture and planning systems to tool use, memory, multi-agent coordination, guardrails, and evaluation. 12 modules with capstone projects.

### [Interview Prep](/interview-prep)
Interview preparation for AI Engineer and ML Engineer roles. Q&A sections for ML fundamentals, transformers, LLMs, and agents. Full system design walkthroughs. Coding patterns in Python. Living roadmap.

---

## Tech Stack

- [Astro](https://astro.build/) — static site framework
- [TailwindCSS](https://tailwindcss.com/) — styling
- [KaTeX](https://katex.org/) — LaTeX math rendering
- [Pagefind](https://pagefind.app/) — static search
- [Expressive Code](https://expressive-code.com/) — syntax highlighting
- TypeScript throughout

---

## Running Locally

```bash
npm install
npm run dev
```

Build for production:

```bash
npm run build
```

The build runs `astro check`, builds the site, generates the Pagefind search index, and copies it to `public/`.

---

## Writing Content

Blog posts go in `src/data/blog/` as `.md` or `.mdx` files with this frontmatter:

```yaml
---
title: Your Post Title
description: A short description
pubDatetime: 2026-01-01T00:00:00Z
tags: [transformers, inference]
---
```

Tutorial/series pages go in `src/pages/` as `.md` or `.mdx` files using the `TutorialPage` layout:

```yaml
---
title: Page Title
layout: ../../layouts/TutorialPage.astro
---
```

LaTeX is supported in both `.md` and `.mdx` files:
- Inline: `$E = mc^2$`
- Block: `$$\sum_{i=0}^{n} x_i$$`

---

## Environment Variables

```bash
# optional — adds Google Search Console verification meta tag
PUBLIC_GOOGLE_SITE_VERIFICATION=your-value
```

---

## Commands

| Command | Action |
|---|---|
| `npm run dev` | Start dev server at `localhost:4321` |
| `npm run build` | Build production site to `./dist/` |
| `npm run preview` | Preview production build locally |
| `npm run sync` | Generate Astro TypeScript types |
| `npm run format` | Format with Prettier |
| `npm run lint` | Lint with ESLint |
