# Moving parts

Source of the scripts in `assets/js`. Jekyll ignores this folder.

| File                                                       | What it does                                                                 | Bundle           |
| :--------------------------------------------------------- | :--------------------------------------------------------------------------- | :--------------- |
| `main.js`                                                  | The room beside the introduction on the home page                            | `room.min.js`    |
| `game.js`                                                  | The guessing game on the home page                                           | `room.min.js`    |
| `host.js`                                                  | The living character in the page heads                                       | `host.min.js`    |
| `sonar.js`                                                 | The page "Wave at me"                                                        | `sonar.min.js`   |
| `viewer.js`, `csi-work.js`, `csi-log.js`, `csi-example.js` | The CSI viewer. Reading and arithmetic run in a worker, `csi-work.min.js`    | `viewer.min.js`  |
| `papers.js`, `drawings.js`                                 | The picture of every paper, which moves when you point at it                 | `papers.min.js`  |
| `manga.js`, `story.js`                                     | The panels of the page "The story so far", which move when you point at them | `manga.min.js`   |
| `ideas.js`                                                 | The figures on the Research page                                             | `ideas.min.js`   |
| `builds.js`                                                | The figures on most project pages                                            | `builds.min.js`  |
| `sempose.js`                                               | The figure, the chart and the sum on the page of SemPose-Fi                  | `sempose.min.js` |
| `testbed.js`, `cloud.js`                                   | The recording session on the testbed page, and its point clouds              | `testbed.min.js` |
| `learn.js`, `scratch/`                                     | The network that learns digits, with the C++ side in `scratch/`              | `learn.min.js`   |
| `ink.js`                                                   | The small 3D engine: shapes, joints, and one cel shader                      |                  |
| `character.js`, `poses.js`, `rooms.js`                     | The character, its poses, and the furniture of the three rooms               |                  |
| `places.js`, `channel.js`, `walker.js`                     | The simulated rooms, the Wi-Fi signal in them, and a walking figure          |                  |
| `stage.js`                                                 | Draws a room and the character to a canvas                                   |                  |
| `figure.js`, `pad.js`                                      | Helpers that the figures share                                               |                  |

These make files, and only have to run when something in them changes:

| File                         | What it makes                                                                 |
| :--------------------------- | :---------------------------------------------------------------------------- |
| `sprites.js`, `sprites.html` | The still pictures in `assets/img/phuc`, `papers` and `story`, for both views |
| `cards.py`                   | The share pictures in `assets/img/cards`                                      |
| `summary.py`                 | `assets/pdf/NguyenHongPhuc_one_page.pdf`, from the page `/summary/`           |
| `light_link.py`              | `assets/data/light-link.json`, the trained network of DAC-JSCC                |
| `scratch/build.sh`           | `assets/js/scratch.wasm`, the layers of CNNfrom_scratchcpp as WebAssembly     |
| `scratch/digits.py`          | `assets/data/digits.webp` and `digits.json`, 2,400 digits of MNIST            |

The strip on the home page uses copies of four story panels, 720 pixels wide, with `-small` in their names.

After a change, run `npm install` once and then `npm run build` here, and commit the new files in `assets/js`.

The rooms, the signals and the figures on the Research page are simulated in the browser. Three things use real code or data: the light link runs our trained encoder and decoder with noise from readings of the real link, the digits are learned by the C++ code from the repository, and the CSI viewer draws whatever file it is given.
