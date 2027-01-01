import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, it, expect, vi } from "vitest";
import ProjectCard from "../ProjectCard";

vi.mock("../../../services/ProjectServices", () => ({
  deleteProject: vi.fn(),
  updateProject: vi.fn(),
}));

vi.mock("../../../shared/logger", () => ({
  default: { error: vi.fn() },
}));

const project = {
  id: "p1",
  name: "Iris Sample Project",
  description: "Iris classification pipeline",
  file_count: 1,
  model_count: 1,
  created_on: "2026-12-10T10:00:00",
};

const renderCard = () =>
  render(
    <MemoryRouter initialEntries={["/projects"]}>
      <Routes>
        <Route
          path="/projects"
          element={<ProjectCard project={project} onDeleted={vi.fn()} onUpdated={vi.fn()} />}
        />
        <Route path="/workspace/:projectId/datasets" element={<p>datasets page</p>} />
      </Routes>
    </MemoryRouter>,
  );

describe("ProjectCard", () => {
  it("links the project name to its workspace", () => {
    renderCard();

    expect(screen.getByRole("link", { name: project.name })).toHaveAttribute(
      "href",
      "/workspace/p1/datasets",
    );
  });

  it("opens the project with the keyboard", async () => {
    const user = userEvent.setup();
    renderCard();

    await user.tab();
    expect(screen.getByRole("link", { name: project.name })).toHaveFocus();

    await user.keyboard("{Enter}");
    expect(screen.getByText("datasets page")).toBeInTheDocument();
  });

  it("opens the project when its name is clicked", async () => {
    const user = userEvent.setup();
    renderCard();

    await user.click(screen.getByRole("link", { name: project.name }));
    expect(screen.getByText("datasets page")).toBeInTheDocument();
  });

  it("stretches the link over the whole card", () => {
    renderCard();

    expect(screen.getByRole("link", { name: project.name })).toHaveClass(
      "after:absolute",
      "after:inset-0",
    );
  });

  it("reaches the project name before its options button", async () => {
    const user = userEvent.setup();
    renderCard();

    await user.tab();
    expect(screen.getByRole("link", { name: project.name })).toHaveFocus();

    await user.tab();
    expect(screen.getByRole("button", { name: `Options for ${project.name}` })).toHaveFocus();
  });

  it("does not open the project from the options menu", async () => {
    const user = userEvent.setup();
    renderCard();

    await user.click(screen.getByRole("button", { name: `Options for ${project.name}` }));
    expect(await screen.findByText("Edit")).toBeInTheDocument();
    expect(screen.queryByText("datasets page")).not.toBeInTheDocument();
  });
});
