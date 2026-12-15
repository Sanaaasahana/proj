import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { App } from "./App.tsx";

describe("App", () => {
  it("shows the product name and a single top-level heading", () => {
    render(<App />);
    expect(screen.getByText("EdgeForge")).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
  });

  it("says plainly that the web interface is not ready and points to the CLI", () => {
    render(<App />);
    const notice = screen.getByRole("region", { name: "The web interface is not ready yet" });
    expect(notice).toHaveTextContent("edgeforge command-line tool");
  });
});
