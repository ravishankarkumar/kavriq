import { getCollection, type CollectionEntry } from "astro:content";
import { SITE } from "@/config";
import { getPath } from "@/utils/getPath";
import { isPublicBlogPost } from "@/utils/isPublicBlogPost";
import { frontmatter as explainer } from "@/pages/explainers/2026/08/15-what-happens-after-you-send-a-prompt-to-chatgpt.md";

export const publication = {
  tagline: "Technology, AI & Careers.",
  description:
    "Exploring how technology is changing the world, the way we work, and the lives we live.",
  subscribe: "https://www.youtube.com/@kavriq?sub_confirmation=1",
  youtube: "https://www.youtube.com/@kavriq",
  podcast: "https://www.youtube.com/playlist?list=PLCy6Wh-MKP2k",
  contact: SITE.profile,
};

export const sections = {
  perspectives: {
    title: "Perspectives",
    description: "Independent commentary on technology, AI, work and society.",
  },
  conversations: {
    title: "Kavriq Conversations",
    description: "Exploring technology through the people shaping it.",
  },
  explainers: {
    title: "Explainers",
    description:
      "Accessible explanations of the ideas and systems shaping technology.",
  },
};

export type Category = keyof typeof sections;
type EditorialEntry = CollectionEntry<"editorial">;
export type Story = Omit<EditorialEntry["data"], "thumbnail"> & {
  href: string;
  thumbnail?: EditorialEntry["data"]["thumbnail"] | string;
};

export const storyPath = (id: string) => `/stories/${id}/`;
export const watchUrl = (id: string) => `https://www.youtube.com/watch?v=${id}`;
export const storyDate = (date: Date) =>
  new Intl.DateTimeFormat("en-IN", {
    dateStyle: "medium",
    timeZone: "Asia/Kolkata",
  }).format(date);

export function editorialStory(entry: EditorialEntry): Story {
  return { ...entry.data, href: storyPath(entry.id) };
}

export function getEditorialEntries() {
  return getCollection(
    "editorial",
    ({ data }) => !data.draft && data.pubDatetime.getTime() <= Date.now()
  );
}

// Explicitly selected editorial work from the pre-existing publication.
// Structured technical sections are never queried to populate these feeds.
export const perspectiveIds = [
  "06-27-ai-hype-vs-reality-mid-2026-check-in",
  "10-06-future-of-ai",
];

export const explainerSlug = "what-happens-after-you-send-a-prompt-to-chatgpt";
export const explainerCanonical = `/explainers/2026/08/15-${explainerSlug}/`;

export function getSelectedPerspectives() {
  return getCollection(
    "blog",
    post =>
      isPublicBlogPost(post) &&
      perspectiveIds.includes(post.id.split("/").at(-1) ?? "")
  );
}

export function perspectiveStory(post: CollectionEntry<"blog">): Story {
  const original = getPath(post.id, post.filePath);
  return {
    ...post.data,
    category: "perspectives",
    featured: false,
    draft: false,
    thumbnail: `${original}/index.png`,
    href: storyPath(post.id.split("/").at(-1) ?? post.id),
  };
}

export const explainerStory: Story = {
  title: explainer.title,
  description: explainer.description,
  pubDatetime: new Date(explainer.pubDatetime),
  author: SITE.author,
  category: "explainers",
  featured: false,
  draft: false,
  href: storyPath(explainerSlug),
};

export async function getStories() {
  const [entries, perspectives] = await Promise.all([
    getEditorialEntries(),
    getSelectedPerspectives(),
  ]);
  return [
    ...entries.map(editorialStory),
    ...perspectives.map(perspectiveStory),
    explainerStory,
  ].sort((a, b) => b.pubDatetime.getTime() - a.pubDatetime.getTime());
}
