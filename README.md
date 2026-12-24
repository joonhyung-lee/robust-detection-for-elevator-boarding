# Robust Detection for Autonomous Elevator Boarding using a Mobile Manipulator

**Accepted at ACPR 2023**

Seungyoun Shin<sup>1</sup>, Joonhyung Lee<sup>1</sup>, Junhyug Noh<sup>2</sup>, Sungjoon Choi<sup>1</sup><br>
<sup>1</sup> Korea University, <sup>2</sup> Ewha Womans University

[Project page](https://joonhyung-lee.github.io/robust-detection-for-elevator-boarding/) | [Interactive demo](https://joonhyung-lee.github.io/robust-detection-for-elevator-boarding/#interactive-demo) | [Paper](https://link.springer.com/chapter/10.1007/978-3-031-47634-1_2)

![The robot navigates to the elevator, calls it, boards, and selects a floor](assets/teaser.png)

## Quick start

You need [uv](https://docs.astral.sh/uv/). It installs the Python packages on the first run.

```sh
git clone --single-branch https://github.com/joonhyung-lee/robust-detection-for-elevator-boarding.git
cd robust-detection-for-elevator-boarding
uv run view.py     # replay the recorded trips in mjlab and Viser
```

Open <http://127.0.0.1:8080>, choose a floor, and drag to look around.

To simulate the trips again, run `uv run sim.py`, or `uv run sim.py 4` for one floor. The web demo also runs locally: `python3 -m http.server --bind 127.0.0.1 -d demo 8000`.

## Method

![One camera image feeds a detection branch for boarding and a segmentation branch for pressing buttons, trained with augmented images](assets/method.png)

- **Detection** reads the floor, direction and door state. The robot boards when the door is open.
- **Segmentation** finds the button. Its center becomes a 3D point, and inverse kinematics (IK) moves the arm there.
- **Dataset augmentation** covers patch, patch-blur and diffusion in-painting images.
- **On the robot**, YOLOv7 runs as a 16-bit TensorRT engine at 75–125 FPS on a Jetson AGX Xavier. ROS 2 connects it with SLAM, navigation and IK.

### Why it is hard

| Difficulty | What happens | Answer |
|---|---|---|
| Every building differs | Floors read B1, G or 1F. Directions are arrows, text or lamps | One label set shared by data from 7 sites |
| Indicators are tiny | A 9 × 21 px digit shrinks to 3 × 7 px at the 640 × 360 network input | Nine 640 × 360 patches at full resolution |
| Labels are imbalanced | Doors are in most images, many floors are rare | Patch-blur hides frequent objects, diffusion in-painting adds scarce labels |

## Results

| Training images | mAP@0.5 | Status accuracy |
|---|---|---|
| Original | 0.730 | 0.813 |
| Patch | 0.784 | 0.878 |
| Patch and blur | 0.779 | 0.879 |

| Real robot, ten trials each | Success |
|---|---|
| Go to the button | 10/10 |
| Press the button | 9/10 |
| Board the elevator | 3/10 |

## What is in this repository

- `sim.py` runs the elevator trip in MuJoCo and checks it: no sideways motion, no collision, and both buttons pressed.
- `view.py` replays the trips in [mjlab](https://github.com/mujocolab/mjlab)'s [Viser](https://viser.studio) scene.
- `robot.xml` is a stand-in robot made of simple shapes. The GAEMI robot model from the paper cannot be redistributed.
- `demo/` is the web viewer with the recorded trips.

The pictures above are simulated. Their boxes and masks come from the simulator, not from the trained networks. The map and the in-painting examples are drawn for illustration. The trained networks and datasets are not included.

## Citation

```bibtex
@inproceedings{shin2023robust,
  title={Robust Detection for Autonomous Elevator Boarding using a Mobile Manipulator},
  author={Shin, Seungyoun and Lee, Joonhyung and Noh, Junhyug and Choi, Sungjoon},
  booktitle={Pattern Recognition (ACPR 2023)},
  series={Lecture Notes in Computer Science},
  pages={15--28},
  publisher={Springer},
  year={2023},
  doi={10.1007/978-3-031-47634-1_2}
}
```

`demo/vendor` contains [three.js](https://threejs.org), MIT License.
