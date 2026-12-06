# Surface Brief: ViT SLAM Studio

## Scope & Mode
- Primary target: `web_ui/index.html` (`Operate` mode)
- Purpose: Single-screen spatial mapping console linking automatically to the Android companion app (`ViT SLAM Cam`), synchronizing Start/Stop/Reset Mapping remotely, fusing IMU motion telemetry, and displaying 2D and 3D map views together.

## Direction contract
- THESIS: Architectural cartography workbench for spatial VIO mapping — treats live 2D floor projection and interactive 3D metric geometry as twin primary surfaces rather than hiding one behind a tab or stuffing telemetry into generic dashboard card grids.
- OWN-WORLD: Deep bathymetric slate ground (`#0d1117`), panel slate (`#151b23`), hairline slate dividers (`#242e3b`), ice-bone primary text (`#e6edf3`), muted pewter labels (`#8b96a5`), and survey teal (`#2dd4bf`) strictly for active tracking trajectories, selected toggles, and primary call-to-action controls; semantic amber (`#f59e0b`) only for standby/IMU-hold states and muted coral (`#f87171`) only for errors. Tabular system sans-serif for interface chrome, monospace reserved strictly for numerical telemetry, coordinates, and IP endpoints.
- STORY: Operator sees auto-detected phone stream status in the header bar, verifies live camera RGB/depth + IMU horizon on the left 2D sensor column and 2D floor projection beside/above, taps Start Mapping (from PC or Phone Remote toggle), watches 2D XZ map and 3D Three.js point cloud grow synchronously, and stops/saves `.ply` or inspects previous scans without leaving the viewport.
- FIRST VIEWPORT: Full-viewport `100vh` workbench grid (`1440x900` desktop): compact top command bar (`52px`) with auto-link status + source actions + primary Start/Stop Mapping toggle, left/side 2D workbench rail (`420px` width) holding the live **2D Top-Down XZ Floor Map** + synchronized **RGB & Metric Depth strip** + **IMU Attitude & Motion Telemetry**, paired directly with the dominant right **3D Spatial WebGL Viewport** (Three.js colored point cloud, trajectory ribbon, 3D camera frustum, view presets, and saved-map loader).
- FORM: Candidate 3 — Twin-Plane Spatial Workbench; seed: b891557ebf5b003d.
- FINISH: "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
