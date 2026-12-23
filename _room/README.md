# Moving parts

Source of the scripts in `assets/js`. Jekyll ignores this folder.

| File                       | What it does                                                             | Bundle          |
| :------------------------- | :----------------------------------------------------------------------- | :-------------- |
| `main.js`                  | The room beside the introduction on the home page                        | `room.min.js`   |
| `game.js`                  | The guessing game on the home page                                       | `room.min.js`   |
| `stage.js`                 | Draws the character and a room to a canvas                               |                 |
| `character.js`, `rooms.js` | The character, its movements and the three rooms                         |                 |
| `toon.js`                  | The cel shading, and the Wi-Fi view that a wave uncovers                 |                 |
| `channel.js`               | The simulated Wi-Fi signal and the colored strip                         |                 |
| `ideas.js`                 | The figures on the Research page                                         | `ideas.min.js`  |
| `builds.js`                | The figures on the project pages                                         | `builds.min.js` |
| `figure.js`                | Helpers that the figures share                                           |                 |
| `poses.js`, `poses.html`   | The still poses in `assets/img/phuc`, on paper and in Wi-Fi view         |                 |
| `cards.py`                 | The share pictures in `assets/img/cards`                                 |                 |
| `light_link.py`            | Turns the trained network of DAC-JSCC into `assets/data/light-link.json` |                 |

After a change, run `npm install` once and then `npm run build` here, and commit the new files in `assets/js`.

Everything on the home page and the Research page is simulated in the browser. The light link on the project page is the exception. It uses our trained encoder and decoder, and noise from readings of the real link.
