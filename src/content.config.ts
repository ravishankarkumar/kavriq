import { defineCollection } from "astro:content";
import { z } from "astro/zod";
import { glob } from "astro/loaders";
import { SITE } from "@/config";

export const BLOG_PATH = "src/pages/blogs/_posts";

const blog = defineCollection({
  loader: glob({ pattern: "**/[^_]*.{md,mdx}", base: `./${BLOG_PATH}` }),
  schema: ({ image }) =>
    z.object({
      author: z.string().default(SITE.author),
      pubDatetime: z.date(),
      modDatetime: z.date().optional().nullable(),
      title: z.string(),
      featured: z.boolean().optional(),
      draft: z.boolean().optional(),
      tags: z.array(z.string()).default(["others"]),
      ogImage: image().or(z.string()).optional(),
      description: z.string(),
      canonicalURL: z.string().optional(),
      hideEditPost: z.boolean().optional(),
      timezone: z.string().optional(),
    }),
});

const editorial = defineCollection({
  loader: glob({
    pattern: "**/[^_]*.{md,mdx}",
    base: "./src/content/editorial",
  }),
  schema: ({ image }) =>
    z.object({
      title: z.string(),
      description: z.string(),
      category: z.enum(["perspectives", "conversations", "explainers"]),
      pubDatetime: z.date(),
      author: z.string().default(SITE.author),
      thumbnail: image().optional(),
      videoId: z
        .string()
        .regex(/^[\w-]{11}$/)
        .optional(),
      duration: z.string().optional(),
      featured: z.boolean().default(false),
      draft: z.boolean().default(false),
      guest: z.object({ name: z.string(), role: z.string() }).optional(),
    }),
});

const editorialExplainer = defineCollection({
  loader: glob({
    pattern: "15-what-happens-after-you-send-a-prompt-to-chatgpt.md",
    base: "./src/pages/explainers/2026/08",
  }),
});

export const collections = { blog, editorial, editorialExplainer };
