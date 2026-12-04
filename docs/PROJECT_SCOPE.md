# Room Planner project scope

The project focuses on measured furniture planning from floorplan images.
The current source, browser assets, model service, tests and documentation
cover this application only. Prior work is retained in Git history.

Browser: original sample predictions; image/manual geometry input; measured
scale; furniture sizes/counts/rooms/rotations/preferences; constrained search;
walking connectivity; up to three distinct feasible layouts; 2D/projected 3D;
manual editing; local save/restore and JSON/SVG export.

Optional Python: official CubiCasa source/checkpoint inference for new images,
bounded temporary uploads, real-SVG evaluation and explicit preparation.

Excluded claims: learned furniture arrangement, unconstrained natural-language
reasoning, physical accessibility certification, global optimality, guaranteed
feasibility, inferred dimensions, and publicly hosted Python inference.
Static HTML never claims that CubiCasa ran on a new image without a service.
