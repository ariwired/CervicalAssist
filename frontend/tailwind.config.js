export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: ["selector", '[data-theme="dark"]'],
  theme: {
    extend: {
      fontFamily: { sans: ["Inter", "Segoe UI", "system-ui", "sans-serif"] },
      colors: {
        surface: "rgb(var(--surface) / <alpha-value>)",
        panel: "rgb(var(--panel) / <alpha-value>)",
        line: "rgb(var(--line) / <alpha-value>)",
        ink: "rgb(var(--ink) / <alpha-value>)",
        muted: "rgb(var(--muted) / <alpha-value>)",
        accent: "rgb(var(--accent) / <alpha-value>)",
        "accent-ink": "rgb(var(--accent-ink) / <alpha-value>)",
        priority: "rgb(var(--priority) / <alpha-value>)",
        "priority-bg": "rgb(var(--priority-bg) / <alpha-value>)",
        inconclusive: "rgb(var(--inconclusive) / <alpha-value>)",
        "inconclusive-bg": "rgb(var(--inconclusive-bg) / <alpha-value>)",
        routine: "rgb(var(--routine) / <alpha-value>)",
        "routine-bg": "rgb(var(--routine-bg) / <alpha-value>)",
        positive: "rgb(var(--positive) / <alpha-value>)",
      },
    },
  },
  plugins: [],
};
