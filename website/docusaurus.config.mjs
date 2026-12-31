const repository = "https://github.com/psyb0t/blood-onnx";
const baseUrl = "/blood-onnx/";
const docsDir = "../docs";

export default {
  title: "blood-onnx",
  tagline: "Create and run ONNX models in Blood",
  url: "https://psyb0t.github.io",
  baseUrl,
  trailingSlash: true,
  headTags: [{
    tagName: "link",
    attributes: { rel: "describedby", href: baseUrl + "llms.txt" },
  }],
  scripts: [{ src: "https://psyb0t.github.io/analytics.js", async: true }],
  future: { faster: { rspackBundler: true, swcJsLoader: true, swcHtmlMinimizer: true } },
  organizationName: "psyb0t",
  projectName: "blood-onnx",
  onBrokenLinks: "throw",
  onBrokenAnchors: "throw",
  markdown: { format: "detect", hooks: { onBrokenMarkdownLinks: "throw" } },
  presets: [["classic", {
    blog: false,
    sitemap: { ignorePatterns: [baseUrl + "search/"] },
    theme: { customCss: "./src/css/theme.css" },
    docs: {
      path: docsDir,
      routeBasePath: "/",
      sidebarPath: "./sidebars.mjs",
      editUrl: repository + "/edit/main/docs/",
    },
  }]],
  themeConfig: {
    navbar: {
      title: "blood-onnx",
      items: [
        { type: "doc", docId: "getting-started", label: "Get started", position: "left" },
        { type: "doc", docId: "authoring", label: "Author a model", position: "left" },
        { type: "doc", docId: "api", label: "API", position: "left" },
        { to: "/search/", label: "Search", position: "right" },
        { href: repository, label: "GitHub", position: "right" },
      ],
    },
    footer: {
      links: [{
        title: "Project",
        items: [
          { label: "Releases", href: repository + "/releases" },
          { label: "Agent index", href: "https://psyb0t.github.io" + baseUrl + "llms.txt" },
          { label: "Full agent docs", href: "https://psyb0t.github.io" + baseUrl + "llms-full.txt" },
          { label: "Buy me a coffee", href: "https://buymeacoffee.com/psyb0t" },
        ],
      }],
    },
    colorMode: { defaultMode: "dark", respectPrefersColorScheme: true },
  },
};
