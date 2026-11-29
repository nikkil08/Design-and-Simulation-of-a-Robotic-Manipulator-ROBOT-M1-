# Design and Simulation of a Robotic Manipulator (ROBOT-M1)

## Autonomous Tower of Hanoi Pick-and-Place Using a 6-DOF Arm

**Author:** Nikkil Prithvin RR  
**Programme:** B.Tech CCE, Amrita Vishwa Vidyapeetham  
**Internship:** Fundamentals of Real-World Robotics and Navigation  
**Project code:** ROBOT-M1  
**Tools:** Python (NumPy, SciPy, Matplotlib), MATLAB Online, URDF  
**Date:** 29 November 2026

> © 2026 Nikkil Prithvin RR. All rights reserved. Please retain author attribution when referencing or reusing this work. This notice does not technically prevent copying.

## Abstract
This report presents a virtual 6-DOF manipulator that autonomously solves a three-disc Tower of Hanoi pick-and-place task. The robot is described using standard D-H parameters and URDF. Forward kinematics and damped least-squares inverse kinematics convert planned waypoints into joint motion. A recursive planner generates seven legal transfers, and clamped cubic splines produce a 60-second trajectory. The supplied tests report 873/1,000 converged random 6-D poses, successful task-target IK, and close MATLAB/Python and URDF/D-H kinematic agreement. Grasping is simulated kinematically; contact physics and hardware validation are outside the current scope.

## Introduction and problem statement

Industrial manipulators perform repetitive material handling, assembly, sorting, and transfer operations. ROBOT-M1 develops a virtual six-degree-of-freedom (6-DOF) manipulator that autonomously solves a three-disc Tower of Hanoi pick-and-place task.

The engineering workflow is problem identification, conceptual design, mathematical and virtual modelling, testing and evaluation, and optimization. The objective is to model a 6-DOF arm using standard Denavit–Hartenberg (D-H) parameters, implement forward and inverse kinematics, and simulate seven autonomous transfers in a 60-second run.

This is a simulation-only project. The gripper is represented by a software state that attaches a disc to the tool centre point (TCP); physical contact forces and grasp stability are not modelled.

## System architecture and methodology

The software pipeline is: recursive Hanoi planner → Cartesian waypoint generator → numerical inverse kinematics → clamped cubic-spline trajectory → sampled joint commands → Python visualization and metrics. A URDF description is generated from the D-H geometry. MATLAB Online is used for independent kinematic checks and playback when Robotics System Toolbox is available.

Software components: Python with NumPy/SciPy for kinematics and trajectory generation; Matplotlib for visualization; URDF for the robot description; MATLAB Online for cross-validation. No physical sensors, microcontroller, motor drivers, or actuators are part of this virtual model.

## Robot design and D-H mathematical model

The arm has six revolute joints. The shoulder is 0.30 m above the base, the upper arm is 0.40 m, the forearm is 0.35 m, and the gripper extends 0.15 m beyond the wrist. Configured joint limits are ±175°.

Standard D-H transform: T(i−1,i) = Rz(θi) · Tz(di) · Tx(ai) · Rx(αi). Multiplying the six homogeneous transforms gives the base-to-TCP pose. Intermediate frames are retained for Jacobian construction and animation.

The nominal sum of upper-arm, forearm, and tool lengths is 0.90 m. This is a geometric reach contribution, not a measured spherical workspace radius.

| Joint | a (m) | α (rad) | d (m) | Variable |
|---|---:|---:|---:|---|
| 1 | 0.00 | π/2 | 0.30 | θ1 |
| 2 | 0.40 | 0 | 0.00 | θ2 |
| 3 | 0.00 | π/2 | 0.00 | θ3 |
| 4 | 0.00 | −π/2 | 0.35 | θ4 |
| 5 | 0.00 | π/2 | 0.00 | θ5 |
| 6 | 0.00 | 0 | 0.15 | θ6 |

## Forward and inverse kinematics

Forward kinematics multiplies the six D-H homogeneous transformation matrices in sequence and returns all intermediate link frames and the TCP transform.

The inverse-kinematics solver uses damped least squares: Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e, where J is the geometric Jacobian, e is the six-dimensional pose error, and λ = 0.05. The largest update is capped at 0.5 rad. Up to 12 randomized restarts are used for difficult targets or joint-limit violations. For a trajectory, each waypoint starts from the previous solution to encourage continuity.

For the task, the tool points vertically downward, with its x-axis directed away from the base.

## Autonomous Tower of Hanoi task

Three pegs A, B, and C are positioned 0.50 m from the base at −35°, 0°, and +35°. Three discs of radii 0.05 m, 0.075 m, and 0.10 m start stacked on peg A. A recursive solver computes the seven legal transfers required to move the stack to peg C.

Each transfer consists of approach to a safe height of 0.30 m, descent, simulated gripper close, lift and carry, lowering onto the destination stack, and simulated gripper release. Waypoints are solved with IK and joined using clamped cubic splines. Endpoint velocity is zero at grasp/release pauses. Segment times are distance-weighted and scaled to a total duration of 60 seconds. The planner enforces the rule that a larger disc is never placed on a smaller one.

## Programming logic and code organization

The control flow initializes the robot and puzzle state, computes the recursive move list, expands each move into waypoints, solves IK sequentially, fits cubic splines, samples joint trajectories, computes FK and motion metrics, then renders the animation and plots.

Intended modules listed in the project notes: dh_model.py (D-H, FK, Jacobian, DLS-IK); make_urdf.py (URDF generation and checks); motion.py (Hanoi planning, waypoints, splines); run_all.py (tests, plots, CSV and metrics); render_video.py (demo video); and matlab/robot_m1_matlab.m (MATLAB import, validation and playback). The individual source files were not included in the supplied materials, so they are not fabricated in this report.

## Simulation setup and core results

Python visualization draws the arm from FK frames, the pegs, and the discs. A disc follows the TCP while the simulated gripper is closed. The video displays the move number, gripper state, and joint velocity. The reported Python video duration is 59.96 seconds at 25 frames per second.

Random-pose IK converged for 873 of 1,000 random full 6-D poses (87.3%). The remaining 12.7% did not converge, attributed to local minima despite randomized restarts. All reported pick-and-place target waypoints converged.

Latest MATLAB output: URDF-versus-D-H FK worst TCP difference 1.408e-13 m; nine combinations of peg angle (−35°, 0°, +35°) and height (0.015, 0.045, 0.075 m) converged; maximum MATLAB IK position error 8.33e-7 mm; MATLAB-versus-Python FK maximum difference 9.11e-9 m. The trajectory contains 2,998 samples over 60.0 seconds.

Reported motion maxima are 1.08 rad/s joint speed, 5.9 rad/s² joint acceleration, and 0.53 m/s TCP speed. These are numerical simulation results, not measured physical accuracy. Very small errors reflect numerical consistency within the model.

| Test | Result |
|---|---|
| DOF | 6 revolute joints; limits ±175° |
| Random 6-D IK | 873/1000 converged (87.3%) |
| Python random IK error | Max 1.0 × 10⁻⁶ mm over converged poses |
| Task waypoint IK | Max 2.8 × 10⁻⁷ mm at 14 targets |
| URDF vs D-H FK (MATLAB) | Worst TCP difference 1.408 × 10⁻¹³ m |
| MATLAB IK target check | 9/9 targets converged; max error 8.33 × 10⁻⁷ mm |
| MATLAB vs Python FK | Max difference 9.11 × 10⁻⁹ m |
| Trajectory | 2,998 samples over 60.0 s; video 59.96 s |
| Peak joint speed / acceleration | 1.08 rad/s; 5.9 rad/s² |
| Peak TCP speed | 0.53 m/s |

## Figures and simulation snapshots

Figure 1 shows the position-error distribution for the 873 converged random poses and the DLS iteration counts.

Figure 2 shows joint positions, velocities, accelerations, and TCP speed over the 60-second trajectory. Shaded regions indicate carrying segments.

Figure 3 shows the 3-D TCP path connecting pegs A, B, and C during the seven planned moves.

Recommended additional MATLAB screenshots: imported robot and frames; URDF-versus-D-H FK comparison; MATLAB IK output; and playback at home, pick, transfer, and place.

## Limitations and future scope

The URDF uses simplified cylinders and boxes; a detailed CAD assembly has not been exported. The gripper is simulated by attaching a disc to the TCP and has no contact physics. ROS/Gazebo and physical hardware tests have not been completed. DLS IK can miss difficult poses due to local minima. Actuator torque, motor sizing, structural deflection, and energy use have not been evaluated.

Future work: analytical or hybrid IK; collision checking; physically based grasp/contact simulation; CAD-derived geometry; ROS 2/Gazebo integration; vision-based object localization; and hardware-in-the-loop testing. These are proposed extensions, not completed features.

## Conclusion

ROBOT-M1 demonstrates a six-revolute-joint manipulator modelled with standard D-H parameters and represented by a URDF generated from the same geometry. DLS inverse kinematics supports the autonomous seven-move Tower of Hanoi task. Clamped cubic splines produce a 60-second trajectory. The supplied MATLAB checks show close URDF/D-H and MATLAB/Python kinematic agreement, with successful convergence at all nine tested task target combinations. The main remaining gaps are physical grasp/contact modelling, CAD detail, and ROS/Gazebo or hardware validation.

## References

J. J. Craig, Introduction to Robotics: Mechanics and Control, 4th ed., Pearson, 2018.

B. Siciliano, L. Sciavicco, L. Villani, and G. Oriolo, Robotics: Modelling, Planning and Control, Springer, 2009.

ROS documentation, URDF — Unified Robot Description Format: https://wiki.ros.org/urdf

MathWorks, Robotics System Toolbox: https://www.mathworks.com/products/robotics.html

SciPy documentation, interpolation: https://docs.scipy.org/doc/scipy/reference/interpolate.html

© 2026 Nikkil Prithvin RR. All rights reserved. Please retain author attribution when referencing or reusing this work. This notice does not technically prevent copying.
