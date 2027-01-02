import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import ProjectsPage from "../ProjectsPage";

vi.mock("../../../services/ProjectServices", () => ({
  getAllProjects: vi.fn(),
  createProject: vi.fn(),
  deleteProject: vi.fn(),
  updateProject: vi.fn(),
}));

vi.mock("../../../shared/logger", () => ({ default: { error: vi.fn() } }));

import { createProject, getAllProjects, updateProject } from "../../../services/ProjectServices";

const renderPage = () =>
  render(
    <MemoryRouter>
      <ProjectsPage />
    </MemoryRouter>,
  );
const success = (data) => ({ data: { success: true, data } });

describe("ProjectsPage", () => {
  beforeEach(() => vi.clearAllMocks());

  it("shows card-shaped loading skeletons while projects are fetched", () => {
    getAllProjects.mockReturnValue(new Promise(() => {}));
    renderPage();

    expect(screen.getByRole("status", { name: "Loading projects" })).toBeInTheDocument();
    expect(screen.getByRole("status").children).toHaveLength(6);
  });

  it("shows the empty state when the API returns no projects", async () => {
    getAllProjects.mockResolvedValue(success([]));
    renderPage();

    expect(await screen.findByRole("heading", { name: "No projects yet" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Create your first project" })).toBeInTheDocument();
  });

  it("removes the loading skeleton after a successful request resolves", async () => {
    getAllProjects.mockResolvedValue(success([]));
    renderPage();

    expect(await screen.findByRole("heading", { name: "No projects yet" })).toBeInTheDocument();
    expect(screen.queryByRole("status", { name: "Loading projects" })).not.toBeInTheDocument();
  });

  it("renders project cards when projects are available", async () => {
    getAllProjects.mockResolvedValue(
      success([
        {
          id: "p1",
          name: "Vision project",
          created_on: "2026-01-01",
          file_count: 2,
          model_count: 1,
        },
      ]),
    );
    renderPage();

    expect(await screen.findByText("Vision project")).toBeInTheDocument();
    expect(screen.getByText("2 files")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "No projects yet" })).not.toBeInTheDocument();
  });

  it("shows an error instead of the empty state when fetching fails", async () => {
    getAllProjects.mockRejectedValue(new Error("Network Error"));
    renderPage();

    expect(await screen.findByRole("alert")).toHaveTextContent("Failed to load projects");
    expect(screen.queryByRole("heading", { name: "No projects yet" })).not.toBeInTheDocument();
  });

  it("shows an error when the API response reports failure", async () => {
    getAllProjects.mockResolvedValue({
      data: { success: false, message: "Project service unavailable" },
    });
    renderPage();

    expect(await screen.findByRole("alert")).toHaveTextContent("Project service unavailable");
    expect(screen.queryByRole("heading", { name: "No projects yet" })).not.toBeInTheDocument();
  });

  it.each([undefined, null])("shows an error when successful response data is %s", async (data) => {
    getAllProjects.mockResolvedValue(success(data));
    renderPage();

    expect(await screen.findByRole("alert")).toHaveTextContent("unexpected response");
    expect(screen.queryByRole("heading", { name: "No projects yet" })).not.toBeInTheDocument();
  });

  it("retries a failed project request", async () => {
    getAllProjects.mockRejectedValueOnce(new Error("Network Error"));
    getAllProjects.mockResolvedValueOnce(success([]));
    renderPage();

    fireEvent.click(await screen.findByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { name: "No projects yet" })).toBeInTheDocument();
    await waitFor(() => expect(getAllProjects).toHaveBeenCalledTimes(2));
  });

  it("opens the existing create-project dialog from the empty state", async () => {
    getAllProjects.mockResolvedValue(success([]));
    createProject.mockResolvedValue(success({ id: "p2", name: "First project" }));
    renderPage();

    fireEvent.click(await screen.findByRole("button", { name: "Create your first project" }));
    expect(await screen.findByRole("heading", { name: "New Project" })).toBeInTheDocument();
  });

  it("keeps the file and model counts after a project is edited", async () => {
    const user = userEvent.setup();
    getAllProjects.mockResolvedValue(
      success([{ id: "p1", name: "Vision project", file_count: 2, model_count: 1 }]),
    );
    // the update response has no counts
    updateProject.mockResolvedValue(success({ id: "p1", name: "Renamed project" }));
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Options for Vision project" }));
    await user.click(await screen.findByText("Edit"));
    const nameInput = screen.getByLabelText("Project Name");
    await user.clear(nameInput);
    await user.type(nameInput, "Renamed project");
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByRole("link", { name: "Renamed project" })).toBeInTheDocument();
    expect(screen.getByText("2 files")).toBeInTheDocument();
    expect(screen.getByText("1 models")).toBeInTheDocument();
  });
});
