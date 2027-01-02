import { useState, useEffect } from "react";
import { FolderPlus, Plus, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import ProjectCard from "./ProjectCard";
import CreateProjectDialog from "./CreateProjectDialog";
import { getAllProjects } from "../../services/ProjectServices";
import logger from "../../shared/logger";

/**
 * Landing page that lists all ML projects.
 *
 * Fetches projects on mount, renders them as cards, and provides a
 * dialog for creating new projects. Displays loading, error, and
 * empty-state UI.
 */
export default function ProjectsPage() {
  const [projects, setProjects] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [dialogOpen, setDialogOpen] = useState(false);

  const fetchProjects = () => {
    setLoading(true);
    setError(null);
    getAllProjects()
      .then((resp) => {
        if (resp.data.success) {
          if (Array.isArray(resp.data.data)) {
            setProjects(resp.data.data);
          } else {
            setError("Received an unexpected response while loading projects");
          }
        } else {
          setError(resp.data.message || "Failed to load projects");
        }
      })
      .catch((err) => {
        logger.error("Failed to load projects:", err);
        setError("Failed to load projects");
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    fetchProjects();
  }, []);

  const handleProjectCreated = (newProject) => {
    setProjects((prev) => [newProject, ...prev]);
  };

  const handleProjectDeleted = (deletedId) => {
    setProjects((prev) => prev.filter((p) => p.id !== deletedId));
  };

  const handleProjectUpdated = (updatedProject) => {
    setProjects((prev) =>
      prev.map((p) => (p.id === updatedProject.id ? { ...p, ...updatedProject } : p)),
    );
  };

  return (
    <div className="min-h-[calc(100vh-3.5rem)] bg-background">
      <div className="mx-auto max-w-6xl px-6 py-8">
        <div className="mb-8 flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold tracking-tight">Projects</h1>
            <p className="mt-1 text-muted-foreground">
              Create and manage your ML pipeline projects.
            </p>
          </div>
          <Button onClick={() => setDialogOpen(true)}>
            <Plus className="mr-2 h-4 w-4" />
            New Project
          </Button>
        </div>

        {loading ? (
          <div
            className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"
            role="status"
            aria-label="Loading projects"
          >
            {Array.from({ length: 6 }, (_, index) => (
              <Card key={index} className="min-h-[190px] animate-pulse p-6">
                <div className="mb-5 space-y-2">
                  <div className="h-5 w-2/3 rounded bg-muted" />
                  <div className="h-4 w-full rounded bg-muted" />
                  <div className="h-4 w-1/2 rounded bg-muted" />
                </div>
                <div className="mb-5 flex gap-3">
                  <div className="h-5 w-20 rounded-full bg-muted" />
                  <div className="h-5 w-24 rounded-full bg-muted" />
                </div>
                <div className="h-3 w-28 rounded bg-muted" />
              </Card>
            ))}
          </div>
        ) : error ? (
          <div className="flex flex-col items-center justify-center gap-4 rounded-lg border border-dashed px-6 py-16 text-center">
            <p className="text-muted-foreground" role="alert">
              {error}
            </p>
            <Button variant="outline" onClick={fetchProjects}>
              <RefreshCw className="mr-2 h-4 w-4" />
              Try again
            </Button>
          </div>
        ) : projects.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-lg border border-dashed px-6 py-16 text-center sm:py-20">
            <div className="mb-5 rounded-full bg-primary/10 p-4 text-primary">
              <FolderPlus className="h-8 w-8" aria-hidden="true" />
            </div>
            <h2 className="text-xl font-semibold tracking-tight">No projects yet</h2>
            <p className="mb-6 mt-2 max-w-md text-sm text-muted-foreground">
              Create a project to organize your datasets, build models, and track training runs.
            </p>
            <Button onClick={() => setDialogOpen(true)}>
              <Plus className="mr-2 h-4 w-4" />
              Create your first project
            </Button>
          </div>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {projects.map((project) => (
              <ProjectCard
                key={project.id}
                project={project}
                onDeleted={handleProjectDeleted}
                onUpdated={handleProjectUpdated}
              />
            ))}
          </div>
        )}
      </div>

      <CreateProjectDialog
        open={dialogOpen}
        onOpenChange={setDialogOpen}
        onCreated={handleProjectCreated}
      />
    </div>
  );
}
