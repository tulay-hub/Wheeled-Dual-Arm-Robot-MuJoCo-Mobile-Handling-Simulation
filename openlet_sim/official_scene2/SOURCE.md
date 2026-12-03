# OpenLET Task 2 scene source

The two original reference files are from commit `62de744c3de933ad269833a3d39545481e316ecf` of [LejuRobotics/kuavo-ros-opensource](https://github.com/LejuRobotics/kuavo-ros-opensource/tree/opensource/openlet_embodied_ai_challenge_2026).

- `task2.xml` is from `src/data_challenge_simulator/models/biped_s400062/xml/task2.xml`.
- `task2_randomization.json` is from `src/data_challenge_simulator/config/task2_randomization.json`.

The original XML references Kuavo robot files and room textures from the full upstream workspace. The H7 builder loads specific box geometry, work table and conveyor geometry and materials from this reference. The model uses the local H7 URDF, a tighter stationary workcell, and X5 side handles. The original files remain intact for comparison.

`textures/ground2.png`, `textures/wall3.png`, and `textures/roof1.png` are the original room textures from `src/kuavo_assets/models/biped_s400062/textures/` at the same commit.

For an unscaled H7 workcell use `build_official_box_scene.py`. It keeps the original table, box, and conveyor geometry, pose, and mass. It uses the original room textures, materials, and lighting. The simulator runtime in the official repository controls conveyor motion externally. The local viewer displays the workcell and H7 model, without the Kuavo scenario controller.
