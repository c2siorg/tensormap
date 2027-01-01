import postcss from "postcss";
import tailwindcss from "tailwindcss";
import { describe, expect, it } from "vitest";
import tailwindConfig from "../../tailwind.config.js";
import { CATEGORY_BG_COLORS, CATEGORY_BORDER_COLORS } from "./registry";

describe("Tailwind content", () => {
  it("generates the layer colours that are only used in TypeScript files", async () => {
    const { css } = await postcss([tailwindcss(tailwindConfig)]).process("@tailwind utilities;", {
      from: undefined,
    });

    const classes = [
      ...Object.values(CATEGORY_BG_COLORS),
      ...Object.values(CATEGORY_BORDER_COLORS),
      "rounded-t-md",
    ];
    expect(classes.filter((name) => !css.includes(`.${name} {`))).toEqual([]);
  });
});
