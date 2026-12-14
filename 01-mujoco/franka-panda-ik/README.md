# Franka Panda IK Pick and Place

The simulated Panda grasped, lifted, transferred and released a free rigid cube at two targets. Final XY errors were 7.32 mm and 4.76 mm. Both runs passed the 35 mm XY threshold, 250 mm minimum lift and 140 mm maximum final height.

## Method

Six-dimensional damped least-squares IK combines Cartesian position and rotation-vector residuals. Joint targets drive MuJoCo actuators; the gripper carries the cube through modeled contact. The rendered demonstration shows the simulated scene. The XY chart is derived from the trajectory CSV; crosses indicate commanded targets and rings mark measured placements.

## Limitations

Two fixed targets in one simulated scene. Contact friction, calibration and real-hardware performance remain untested.

## Artifacts

- [Demo](media/demo.mp4)
- [Metrics](metrics.json)
- [Raw result](results/trajectory.csv)
- [Reproduction](reproduction.md)
- [Technical notes in Chinese](technical-notes.md)
- [Sources](sources.md)

## Screenshot captions

- [01-approach](media/screenshots/01-approach.png) · The open gripper approaches the cube.
- [02-descent](media/screenshots/02-descent.png) · The arm descends toward grasp height.
- [03-grasp](media/screenshots/03-grasp.png) · The gripper closes on the free cube.
- [04-lift](media/screenshots/04-lift.png) · The gripper lifts the cube from the table.
- [05-transfer](media/screenshots/05-transfer.png) · The arm transfers the cube toward the target.
- [06-placement](media/screenshots/06-placement.png) · The arm lowers the cube to the placement height.
- [07-release](media/screenshots/07-release.png) · The fingers open to release the cube.
- [08-retreat](media/screenshots/08-retreat.png) · The arm retreats after release.
- [09-trajectory](media/screenshots/09-trajectory.png) · Both trials show the recorded XY paths for the gripper and cube.
