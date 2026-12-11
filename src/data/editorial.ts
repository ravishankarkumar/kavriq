import { getCollection, type CollectionEntry } from "astro:content";
import { SITE } from "@/config";
import { getPath } from "@/utils/getPath";
import { isPublicBlogPost } from "@/utils/isPublicBlogPost";
import { frontmatter as explainer } from "@/pages/explainers/2026/08/15-what-happens-after-you-send-a-prompt-to-chatgpt.md";
import { approvedLegacyArticles } from "./editorial-selection";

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
  id: string;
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
  return { ...entry.data, id: entry.id, href: storyPath(entry.id) };
}

export async function getEditorialEntries() {
  const published = await getCollection(
    "editorial",
    ({ data }) =>
      data.approved &&
      data.status === "published" &&
      data.pubDatetime.getTime() <= Date.now()
  );
  const episodeIds = new Set(
    published
      .filter(({ data }) => data.format === "full-podcast")
      .map(({ id }) => id)
  );
  return published.filter(
    ({ data }) => !data.parentEpisode || episodeIds.has(data.parentEpisode)
  );
}

// Explicitly selected editorial work from the pre-existing publication.
// Structured technical sections are never queried to populate these feeds.
const existingPerspectiveAliases = [
  "06-27-ai-hype-vs-reality-mid-2026-check-in",
  "10-06-future-of-ai",
];

export const explainerSlug = "what-happens-after-you-send-a-prompt-to-chatgpt";
export const explainerCanonical = `/explainers/2026/08/15-${explainerSlug}/`;

export function getLegacyPerspectives() {
  return getCollection(
    "blog",
    post =>
      isPublicBlogPost(post) &&
      existingPerspectiveAliases.includes(post.id.split("/").at(-1) ?? "")
  );
}

export function perspectiveStory(post: CollectionEntry<"blog">): Story {
  const original = getPath(post.id, post.filePath);
  const id = post.id.split("/").at(-1) ?? post.id;
  return {
    ...post.data,
    id,
    category: "perspectives",
    format: "article",
    status: "published",
    approved: approvedLegacyArticles.has(id),
    thumbnail: `${original}/index.png`,
    href: storyPath(id),
  };
}

export const explainerStory: Story = {
  id: explainerSlug,
  title: explainer.title,
  description: explainer.description,
  pubDatetime: new Date(explainer.pubDatetime),
  author: SITE.author,
  category: "explainers",
  format: "article",
  status: "published",
  approved: approvedLegacyArticles.has(explainerSlug),
  href: storyPath(explainerSlug),
};

export async function getStories() {
  const [entries, perspectives] = await Promise.all([
    getEditorialEntries(),
    getLegacyPerspectives(),
  ]);
  return [
    ...entries.map(editorialStory),
    ...perspectives.map(perspectiveStory).filter(story => story.approved),
    ...(explainerStory.approved ? [explainerStory] : []),
  ].sort((a, b) => b.pubDatetime.getTime() - a.pubDatetime.getTime());
}

export function storyLabel(story: Story) {
  switch (story.format) {
    case "full-podcast":
      return "Full Conversation";
    case "podcast-highlight":
      return "Conversation Highlight";
    case "short":
      return "Short";
    case "solo-video":
      return story.category === "explainers"
        ? "Video Explainer"
        : "Video Perspective";
    case "article":
      return story.category === "perspectives"
        ? "Perspective · Article"
        : "Article";
  }
}
