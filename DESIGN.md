# Design System — ViT SLAM Studio

## Surface Mode
- **Operate**: Single-screen spatial mapping console pairing live 2D floor projection & camera/IMU telemetry alongside an interactive 3D WebGL viewport.

## Color Tokens
- `--bg`: `#0d1117` (primary canvas & 3D backdrop)
- `--surface`: `#151b23` (command bar, 2D workbench column, telemetry footer)
- `--surface-raised`: `#1b222d` (buttons, status pills)
- `--border`: `#242e3b`, `--border-strong`: `#324052`
- `--text`: `#e6edf3`, `--text-secondary`: `#a7b4c4`, `--text-muted`: `#8d9bad`
- `--accent`: `#2dd4bf` (active phone link, 2D/3D trajectory line, primary Start Mapping CTA)
- `--ok`: `#34d399` (active tracking, camera origin), `--warn`: `#f59e0b` (standby / IMU hold / heading cone), `--danger`: `#f87171` (errors / stop action)

## Typography
- Interface chrome: system sans stack (`-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`), `h1` `18px` (`-0.02em`), `h2` `14px`, body `13px`.
- Monospace (`ui-monospace`, `tabular-nums`): strictly numeric coordinates, metrics, depth/IMU values, and stream endpoints.

## Layout & Breakpoints
- Desktop (`> 1180px`): `420px` 2D workbench rail + `1fr` 3D WebGL viewport (`100vh`).
- Laptop (`861px–1180px`): `360px` 2D workbench rail + `1fr` 3D WebGL viewport side by side.
- Tablet & Mobile (`<= 860px`): single-column stack placing the interactive 3D viewport first (`380px` height) followed by the 2D floor map and IMU readout.
