/* Makes the still pictures. Run "npm run sprites" and open sprites.html.
   sprite("read") draws a pose of the character for assets/img/phuc.
   paper("sempose") draws the picture of a paper for assets/img/papers and returns the color behind it.
   story("desk") draws a panel of the page /story/ for assets/img/story, on a canvas of its own.
   All take true as a second argument for the Wi-Fi view. */
import { Painter } from "./ink.js";
import { WIDTH, HEIGHT, strike, paintPose } from "./poses.js";
import { DRAWINGS, paint } from "./drawings.js";
import { PANELS, makePanel, paintPanel } from "./story.js";

const painter = new Painter(document.querySelector("canvas"), true);
window.sprite = (name, wifi = false) => {
  painter.resize(WIDTH, HEIGHT);
  paintPose(painter, strike(name), wifi);
};
window.papers = Object.keys(DRAWINGS);
window.paper = (name, wifi = false, t = 0) => {
  painter.resize(1200, 900);
  const drawing = DRAWINGS[name](wifi);
  paint(painter, drawing, wifi, t);
  return drawing.back[wifi ? 1 : 0];
};
window.panels = Object.keys(PANELS);
window.story = (name, wifi = false, t = 0) => {
  const panel = makePanel(name, wifi);
  const out = document.createElement("canvas");
  [out.width, out.height] = panel.size;
  paintPanel(painter, panel, out.getContext("2d"), t);
  return out;
};
window.ready = true;
